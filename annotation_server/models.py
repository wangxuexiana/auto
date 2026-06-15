from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    """前端启动一次 agent 运行时传入的参数。"""

    url: str = Field(..., min_length=1)
    task: str = Field("根据页面说明完成当前数据标注", min_length=1)
    max_steps: int = Field(50, ge=1, le=80)
    browser: Literal["chromium", "firefox", "webkit"] = "chromium"
    headed: bool = True
    slow_mo: int = Field(0, ge=0, le=5000)
    viewport_width: int = Field(1920, ge=640, le=3840)
    viewport_height: int = Field(1080, ge=480, le=2160)
    no_vision: bool = False
    allow_submit: bool = False
    wait_for_login: bool = True
    login_timeout: float = Field(600, ge=5, le=3600)
    login_check_interval: float = Field(2, ge=0.5, le=30)
    skip_llm_check: bool = False
    reset_workflow_memory: bool = False
    use_workflow_memory: bool = True
    keep_browser_open: bool = True


class RunSummary(BaseModel):
    """返回给前端展示的运行状态。"""

    id: str
    status: Literal["queued", "running", "submitting", "correcting", "completed", "failed"]
    created_at: datetime
    updated_at: datetime
    request: RunRequest
    logs: list[str] = Field(default_factory=list)
    final_answer: str | None = None
    error: str | None = None
    step_count: int = 0
    screenshot_dir: str | None = None
    trace_path: str | None = None
    latest_screenshot_url: str | None = None
    browser_open: bool = False


class TraceStep(BaseModel):
    """trace JSONL 中的一条动作记录。"""

    step: int | None = None
    thought: str | None = None
    action: dict | None = None
    tool_result: str | None = None
    screenshot: str | None = None
    screenshot_url: str | None = None
    event: str | None = None
    error: str | None = None


class CorrectionRequest(BaseModel):
    """用户纠偏输入；可选择写入长期经验。"""

    task_type: str = "coding_aesthetic_pairwise_singleimage"
    feedback: str = Field(..., min_length=1)
    original_answer: str = ""
    revised_answer: str = ""
    learned_rule: str = ""
    scope: Literal["reusable", "one_off"] = "reusable"
    run_id: str | None = None
    apply_to_current_page: bool = False
    correction_max_steps: int = Field(6, ge=1, le=20)


class CorrectionRecord(BaseModel):
    """保存后的纠偏记录。"""

    id: str
    created_at: datetime
    task_type: str
    feedback: str
    original_answer: str
    revised_answer: str
    learned_rule: str
    scope: Literal["reusable", "one_off"]
    jsonl_path: str
    learned_patterns_path: str | None = None
    applied_to_run_id: str | None = None
    apply_result: str | None = None


def as_posix_or_none(path: Path | None) -> str | None:
    return path.as_posix() if path else None
