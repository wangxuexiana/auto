from __future__ import annotations

import json
import threading
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from browse_agent import AgentConfig, ReActBrowserAgent
from main import check_llm_connection, resolve_auth_state_paths

from .models import CorrectionRequest, RunRequest, RunSummary, TraceStep


@dataclass
class RunJob:
    """后端内存中的一次运行记录。"""

    id: str
    request: RunRequest
    created_at: datetime
    updated_at: datetime
    status: str = "queued"
    logs: list[str] = field(default_factory=list)
    final_answer: str | None = None
    error: str | None = None
    step_count: int = 0
    screenshot_dir: Path | None = None
    trace_path: Path | None = None
    future: Future | None = None
    agent: ReActBrowserAgent | None = None
    browser_open: bool = False


class RunManager:
    """后台运行 agent，并提供状态、trace 和截图给前端查询。"""

    def __init__(self, *, output_root: str | Path = "output/runs") -> None:
        self.output_root = Path(output_root)
        self._jobs: dict[str, RunJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="annotation-agent")

    def start(self, request: RunRequest) -> RunSummary:
        with self._lock:
            running = [
                job
                for job in self._jobs.values()
                if job.status in {"queued", "running", "submitting", "correcting"}
            ]
            if running:
                raise RuntimeError(f"已有任务正在运行: {running[0].id}")

            run_id = uuid.uuid4().hex[:12]
            created_at = _now()
            job = RunJob(id=run_id, request=request, created_at=created_at, updated_at=created_at)
            self._jobs[run_id] = job
            job.future = self._executor.submit(self._run_job, job)
            return self._summary(job)

    def list(self) -> list[RunSummary]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)
            return [self._summary(job) for job in jobs]

    def get(self, run_id: str) -> RunSummary:
        with self._lock:
            return self._summary(self._require_job(run_id))

    def trace(self, run_id: str) -> list[TraceStep]:
        with self._lock:
            job = self._require_job(run_id)
            trace_path = job.trace_path
        if not trace_path or not trace_path.exists():
            return []

        steps: list[TraceStep] = []
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            screenshot_url = None
            screenshot = record.get("screenshot")
            if screenshot:
                screenshot_url = self._screenshot_url(run_id, Path(screenshot).name)
            steps.append(
                TraceStep(
                    step=record.get("step"),
                    thought=record.get("thought"),
                    action=record.get("action"),
                    tool_result=record.get("tool_result"),
                    screenshot=screenshot,
                    screenshot_url=screenshot_url,
                    event=record.get("event"),
                    error=record.get("error"),
                )
            )
        return steps

    def screenshot_path(self, run_id: str, filename: str) -> Path:
        with self._lock:
            job = self._require_job(run_id)
            screenshot_dir = job.screenshot_dir
        if not screenshot_dir:
            raise FileNotFoundError(filename)
        target = (screenshot_dir / filename).resolve()
        root = screenshot_dir.resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise FileNotFoundError(filename) from exc
        if target.suffix.lower() != ".png":
            raise FileNotFoundError(filename)
        if not target.exists():
            raise FileNotFoundError(filename)
        return target

    def apply_correction(self, run_id: str, request: CorrectionRequest) -> str:
        """把用户纠偏应用到当前仍打开的浏览器页面。"""
        with self._lock:
            job = self._require_job(run_id)
            if job.status in {"queued", "running", "submitting", "correcting"}:
                raise RuntimeError("当前任务还在运行，暂时不能应用纠偏。")
            agent = job.agent
            if agent is None or not agent.browser_is_open():
                raise RuntimeError("当前任务没有保留可继续操作的浏览器页面。")
            job.status = "correcting"
            job.updated_at = _now()
            job.logs.append("正在按用户纠偏重新调整当前页面答案。")

        try:
            result = agent.revise_current_page(
                feedback=request.feedback,
                original_answer=request.original_answer,
                revised_answer=request.revised_answer,
                learned_rule=request.learned_rule,
                max_steps=request.correction_max_steps,
            )
        except Exception as exc:
            with self._lock:
                job = self._require_job(run_id)
                job.status = "failed"
                job.error = f"纠偏应用失败: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                job.updated_at = _now()
                job.browser_open = bool(agent and agent.browser_is_open())
                job.logs.append("纠偏应用失败。")
            raise

        with self._lock:
            job = self._require_job(run_id)
            job.status = "completed"
            job.final_answer = result.final_answer
            job.step_count += len(result.steps)
            job.updated_at = _now()
            job.browser_open = agent.browser_is_open()
            job.logs.append(f"纠偏已应用到当前页面，执行修正步数: {len(result.steps)}。")
        return result.final_answer

    def submit_and_continue(self, run_id: str) -> RunSummary:
        """人工确认当前题可提交后，提交页面并继续跑下一题。"""
        with self._lock:
            job = self._require_job(run_id)
            if job.status in {"queued", "running", "submitting", "correcting"}:
                raise RuntimeError("当前任务还在运行，暂时不能提交并继续。")
            if job.status == "failed":
                raise RuntimeError("当前任务已失败，请先处理失败原因后再继续。")
            agent = job.agent
            if agent is None or not agent.browser_is_open():
                raise RuntimeError("当前任务没有保留可继续操作的浏览器页面。")
            job.status = "submitting"
            job.error = None
            job.updated_at = _now()
            job.logs.append("人工确认提交当前题，准备进入下一题。")
            job.future = self._executor.submit(self._submit_and_continue_job, job.id)
            return self._summary(job)

    def close_browser(self, run_id: str) -> dict[str, object]:
        """手动关闭某次运行保留的浏览器窗口。"""
        with self._lock:
            job = self._require_job(run_id)
            agent = job.agent
        if agent is not None:
            agent.close_active_browser()
        with self._lock:
            job = self._require_job(run_id)
            job.browser_open = False
            job.updated_at = _now()
            job.logs.append("已手动关闭该运行保留的浏览器。")
        return {"ok": True, "run_id": run_id, "browser_open": False}

    def restart_blockers(self) -> list[str]:
        """返回当前阻止服务重启的运行状态。"""
        with self._lock:
            blockers: list[str] = []
            for job in self._jobs.values():
                if job.status in {"queued", "running", "submitting", "correcting"}:
                    blockers.append(f"任务 {job.id} 仍在{job.status}")
                elif job.browser_open:
                    blockers.append(f"任务 {job.id} 仍保留浏览器页面")
            return blockers

    def _submit_and_continue_job(self, run_id: str) -> None:
        with self._lock:
            job = self._require_job(run_id)
            agent = job.agent
            request = job.request
        if agent is None:
            self._fail(run_id, "当前任务没有可继续操作的 agent。")
            return
        try:
            result = agent.submit_current_page_and_continue(
                task=request.task,
                max_steps=request.max_steps,
            )
        except Exception as exc:
            self._fail(run_id, f"提交并继续失败: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            return

        with self._lock:
            job = self._require_job(run_id)
            job.status = "completed"
            job.final_answer = result.final_answer
            job.step_count += len(result.steps)
            job.updated_at = _now()
            job.browser_open = bool(job.agent and job.agent.browser_is_open())
            job.logs.append(f"已提交上一题并完成下一题填写，新增执行步数: {len(result.steps)}。")

    def _run_job(self, job: RunJob) -> None:
        self._set_status(job.id, "running", "任务已启动。")
        try:
            request = job.request
            run_dir = self.output_root / job.id
            screenshot_dir = run_dir / "playwright"
            trace_path = run_dir / "react-trace.jsonl"
            run_dir.mkdir(parents=True, exist_ok=True)
            self._set_paths(job.id, screenshot_dir=screenshot_dir, trace_path=trace_path)

            config = AgentConfig.from_env(
                max_steps=request.max_steps,
                use_vision=not request.no_vision,
            )
            if not request.skip_llm_check:
                self._append_log(job.id, "正在检查 LLM 连通性。")
                check_llm_connection(config)

            args = _AuthArgs()
            storage_state, save_storage_state = resolve_auth_state_paths(args)
            if storage_state:
                self._append_log(job.id, f"登录态加载: {storage_state}")
            if save_storage_state:
                self._append_log(job.id, f"登录态保存: {save_storage_state}")

            agent = ReActBrowserAgent(
                config=config,
                browser_name=request.browser,
                headed=request.headed or request.wait_for_login,
                slow_mo=request.slow_mo,
                viewport_width=request.viewport_width,
                viewport_height=request.viewport_height,
                screenshot_dir=screenshot_dir,
                trace_path=trace_path,
                storage_state=storage_state,
                save_storage_state=save_storage_state,
                wait_for_login=request.wait_for_login,
                login_timeout_seconds=request.login_timeout,
                login_check_interval_seconds=request.login_check_interval,
                keep_browser_open=request.keep_browser_open,
                pause_on_keep_open=False,
                allow_submit=request.allow_submit,
                use_workflow_memory=request.use_workflow_memory,
                reset_workflow_memory=request.reset_workflow_memory,
                threaded_browser=True,
            )
            self._set_agent(job.id, agent)
            result = agent.run(url=request.url, task=request.task)
            self._complete(
                job.id,
                final_answer=result.final_answer,
                step_count=len(result.steps),
                latest_screenshot=result.last_observation.screenshot_path,
            )
        except Exception as exc:
            self._fail(job.id, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _require_job(self, run_id: str) -> RunJob:
        job = self._jobs.get(run_id)
        if not job:
            raise KeyError(run_id)
        return job

    def _summary(self, job: RunJob) -> RunSummary:
        latest_screenshot_url = None
        if job.screenshot_dir and job.screenshot_dir.exists():
            screenshots = sorted(job.screenshot_dir.glob("step-*.png"))
            if screenshots:
                latest_screenshot_url = self._screenshot_url(job.id, screenshots[-1].name)
        return RunSummary(
            id=job.id,
            status=job.status,  # type: ignore[arg-type]
            created_at=job.created_at,
            updated_at=job.updated_at,
            request=job.request,
            logs=list(job.logs[-80:]),
            final_answer=job.final_answer,
            error=job.error,
            step_count=job.step_count,
            screenshot_dir=str(job.screenshot_dir) if job.screenshot_dir else None,
            trace_path=str(job.trace_path) if job.trace_path else None,
            latest_screenshot_url=latest_screenshot_url,
            browser_open=job.browser_open,
        )

    def _set_status(self, run_id: str, status: str, log: str) -> None:
        with self._lock:
            job = self._require_job(run_id)
            job.status = status
            job.updated_at = _now()
            job.logs.append(log)

    def _set_paths(self, run_id: str, *, screenshot_dir: Path, trace_path: Path) -> None:
        with self._lock:
            job = self._require_job(run_id)
            job.screenshot_dir = screenshot_dir
            job.trace_path = trace_path
            job.updated_at = _now()

    def _set_agent(self, run_id: str, agent: ReActBrowserAgent) -> None:
        with self._lock:
            job = self._require_job(run_id)
            job.agent = agent
            job.browser_open = agent.browser_is_open()
            job.updated_at = _now()

    def _append_log(self, run_id: str, log: str) -> None:
        with self._lock:
            job = self._require_job(run_id)
            job.logs.append(log)
            job.updated_at = _now()

    def _complete(self, run_id: str, *, final_answer: str, step_count: int, latest_screenshot: Path) -> None:
        with self._lock:
            job = self._require_job(run_id)
            job.status = "completed"
            job.final_answer = final_answer
            job.step_count = step_count
            job.updated_at = _now()
            job.browser_open = bool(job.agent and job.agent.browser_is_open())
            job.logs.append(f"任务完成，执行步数: {step_count}，最后截图: {latest_screenshot}")

    def _fail(self, run_id: str, error: str) -> None:
        with self._lock:
            job = self._require_job(run_id)
            job.status = "failed"
            job.error = error
            job.updated_at = _now()
            job.browser_open = bool(job.agent and job.agent.browser_is_open())
            job.logs.append("任务失败。")

    @staticmethod
    def _screenshot_url(run_id: str, filename: str) -> str:
        return f"/api/runs/{run_id}/screenshots/{filename}"


class _AuthArgs:
    """复用 CLI 的登录态路径解析逻辑。"""

    storage_state: str | None = None
    save_storage_state: str | None = None
    no_auto_auth_state = False


def _now() -> datetime:
    return datetime.now(timezone.utc)
