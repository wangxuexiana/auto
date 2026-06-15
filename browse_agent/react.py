from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .browser_tools import BrowserObservation, BrowserSession, ThreadedBrowserSession
from .config import AgentConfig
from .llm import OpenAICompatibleChatClient
from .prompts import SYSTEM_PROMPT, build_user_message
from .workflow_memory import WorkflowMemoryStore
from .workflow_spec import WorkflowSpecStore


@dataclass(frozen=True)
class AgentStep:
    """记录一次 ReAct 动作，便于调试、回放和写入 trace。"""

    index: int
    thought: str
    action: dict[str, Any]
    tool_result: str
    screenshot_path: Path


@dataclass(frozen=True)
class RunResult:
    """一次 agent 运行的最终结果。"""

    final_answer: str
    steps: list[AgentStep]
    last_observation: BrowserObservation


class ReActBrowserAgent:
    """把 LLM 决策和 Playwright 工具执行串成 ReAct 循环。"""

    def __init__(
        self,
        *,
        config: AgentConfig,
        browser_name: str = "chromium",
        headed: bool = False,
        slow_mo: int = 0,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        screenshot_dir: str | Path = "output/playwright",
        trace_path: str | Path = "output/playwright/react-trace.jsonl",
        storage_state: str | Path | None = None,
        save_storage_state: str | Path | None = None,
        wait_for_login: bool = True,
        login_timeout_seconds: float = 600,
        login_check_interval_seconds: float = 2,
        keep_browser_open: bool = True,
        pause_on_keep_open: bool = True,
        allow_submit: bool = False,
        use_workflow_memory: bool = True,
        workflow_memory_dir: str | Path = "memory/workflows",
        reset_workflow_memory: bool = False,
        workflow_spec_dir: str | Path = "workflows",
        threaded_browser: bool = False,
    ) -> None:
        self.config = config
        self.browser_name = browser_name
        self.headed = headed
        self.slow_mo = slow_mo
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.screenshot_dir = Path(screenshot_dir)
        self.trace_path = Path(trace_path)
        self.storage_state = Path(storage_state) if storage_state else None
        self.save_storage_state = Path(save_storage_state) if save_storage_state else None
        self.wait_for_login = wait_for_login
        self.login_timeout_seconds = login_timeout_seconds
        self.login_check_interval_seconds = login_check_interval_seconds
        self.keep_browser_open = keep_browser_open
        self.pause_on_keep_open = pause_on_keep_open
        self.allow_submit = allow_submit
        self.use_workflow_memory = use_workflow_memory
        self.reset_workflow_memory = reset_workflow_memory
        self.threaded_browser = threaded_browser
        self.workflow_memory_store = WorkflowMemoryStore(workflow_memory_dir)
        self.workflow_spec_store = WorkflowSpecStore(workflow_spec_dir)
        self.llm = OpenAICompatibleChatClient(
            api_key=config.api_key,
            base_url=config.base_url,
            model_id=config.model_id,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        self.active_browser_session: BrowserSession | ThreadedBrowserSession | None = None
        self._revision_round = 0

    def run(self, *, url: str, task: str) -> RunResult:
        """打开标注页面，持续观察-思考-行动，直到 Finish 或达到步数上限。"""
        workflow_spec = self.workflow_spec_store.load_for_url(url)
        allow_submit = self.allow_submit
        if workflow_spec and workflow_spec.allows_auto_submit() is not None:
            allow_submit = bool(workflow_spec.allows_auto_submit())
        workflow_memory = None
        if self.use_workflow_memory:
            if self.reset_workflow_memory:
                self.workflow_memory_store.reset(url)
            elif self.trace_path.exists():
                workflow_memory = self.workflow_memory_store.learn_from_trace(url, self.trace_path)
            workflow_memory = workflow_memory or self.workflow_memory_store.load(url)
        if self.trace_path.exists():
            self.trace_path.unlink()
        steps: list[AgentStep] = []
        runtime_state: dict[str, Any] = {
            "prompt_read_confirmed": False,
            "skipped_repeated_prompt_actions": 0,
            "evidence_inspected": False,
            "detailed_comparison_done": False,
            "visual_comparison_summary": "",
            "skipped_uninspected_answer_actions": 0,
            "skipped_unchecked_comparison_actions": 0,
            "skipped_repeated_evidence_actions": 0,
            "skipped_overlong_reason_actions": 0,
            "allow_submit": allow_submit,
            "workflow_spec": workflow_spec,
            "workflow_memory": workflow_memory,
        }
        session_cls = ThreadedBrowserSession if self.threaded_browser else BrowserSession
        with session_cls(
            browser_name=self.browser_name,
            headed=self.headed,
            slow_mo=self.slow_mo,
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
            screenshot_dir=self.screenshot_dir,
            storage_state=self.storage_state,
            save_storage_state=self.save_storage_state,
            keep_open=self.keep_browser_open,
            pause_on_keep_open=self.pause_on_keep_open,
        ) as browser:
            self.active_browser_session = browser
            browser.goto(url)
            if self.wait_for_login:
                try:
                    login_result = browser.wait_for_manual_login(
                        timeout_seconds=self.login_timeout_seconds,
                        check_interval_seconds=self.login_check_interval_seconds,
                    )
                except Exception as exc:
                    observation = browser.observe(step=0)
                    return RunResult(
                        final_answer=f"等待人工登录失败: {type(exc).__name__}: {exc}",
                        steps=steps,
                        last_observation=observation,
                    )
                self._append_trace({"step": 0, "event": "login_check", "result": login_result})
            observation = browser.observe(step=0)

            for step_index in range(1, self.config.max_steps + 1):
                # 每轮只给模型最近几步轨迹和当前页面观察，控制上下文长度。
                history = self._format_history(steps)
                observation_text = self._with_runtime_notes(
                    observation.to_prompt_text(),
                    runtime_state,
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    build_user_message(
                        question=task,
                        history=history,
                        observation=observation_text,
                        screenshot_path=observation.screenshot_path,
                        use_vision=self.config.use_vision,
                    ),
                ]
                try:
                    response = self.llm.complete(messages)
                except Exception as exc:
                    self._append_trace(
                        {
                            "step": step_index,
                            "event": "llm_error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "screenshot": str(observation.screenshot_path),
                        }
                    )
                    return RunResult(
                        final_answer=(
                            f"LLM 调用失败: {type(exc).__name__}: {exc}\n"
                            "请检查 .env 中的 LLM_MODEL_ID、LLM_BASE_URL，以及该模型是否有权限。"
                        ),
                        steps=steps,
                        last_observation=observation,
                    )
                try:
                    thought, action = parse_react_response(response.text)
                except Exception as exc:
                    thought = "模型输出的动作格式无法解析。"
                    action = {"tool": "parse_error", "args": {}, "raw": response.text}
                    tool_result = f"模型动作解析错误: {type(exc).__name__}: {exc}"
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue

                # Finish 是 ReAct 的终止动作，不再继续操作浏览器。
                if action["tool"] == "finish":
                    if action.get("_source") != "finish_bracket":
                        tool_result = "拒绝结束：finish 必须使用 Finish[最终答案] 格式，不能作为 JSON 工具调用。"
                        observation = browser.observe(step=step_index)
                        agent_step = AgentStep(
                            index=step_index,
                            thought=thought,
                            action=action,
                            tool_result=tool_result,
                            screenshot_path=observation.screenshot_path,
                        )
                        steps.append(agent_step)
                        self._append_step_trace(step_index, thought, action, tool_result, observation)
                        continue
                    finish_blocker = _finish_blocker(observation, runtime_state)
                    if finish_blocker:
                        tool_result = f"拒绝结束：当前页面仍有未完成迹象：{finish_blocker}"
                        observation = browser.observe(step=step_index)
                        agent_step = AgentStep(
                            index=step_index,
                            thought=thought,
                            action=action,
                            tool_result=tool_result,
                            screenshot_path=observation.screenshot_path,
                        )
                        steps.append(agent_step)
                        self._append_step_trace(step_index, thought, action, tool_result, observation)
                        continue
                    self._append_trace(
                        {
                            "step": step_index,
                            "thought": thought,
                            "action": action,
                            "screenshot": str(observation.screenshot_path),
                        }
                    )
                    return RunResult(
                        final_answer=str(action["args"]["answer"]),
                        steps=steps,
                        last_observation=observation,
                    )

                if _is_submit_action(action, observation) and not allow_submit:
                    tool_result = (
                        "已阻止自动提交：当前动作会点击“提交/继续下一题”。"
                        "默认安全策略不允许 agent 自动提交标注；页面已保留，需人工复核后手动提交，"
                        "或下次启动时显式添加 --allow-submit。"
                    )
                    self._learn_workflow_from_step(runtime_state, action, tool_result)
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    return RunResult(
                        final_answer=tool_result,
                        steps=steps,
                        last_observation=observation,
                    )
                if (
                    _is_answer_action(action, observation)
                    and (
                        _requires_evidence_inspection(observation)
                        or _workflow_spec_requires_evidence(runtime_state)
                    )
                    and not runtime_state.get("evidence_inspected")
                ):
                    runtime_state["skipped_uninspected_answer_actions"] += 1
                    tool_result = (
                        "已阻止直接标注：当前页面存在可检查的产物/证据入口，但还没有先查看证据。"
                        "不能只根据外层标注页、缩略图或页面框架下判断；下一步请先使用 inspect_artifacts，"
                        "查看当前任务真正需要评估的产物/预览/链接/对比/详情后，再填写结论或理由。"
                    )
                    self._learn_workflow_from_step(runtime_state, action, tool_result)
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                comparison_blocker = _detailed_comparison_blocker(action, observation, runtime_state)
                if comparison_blocker:
                    runtime_state["skipped_unchecked_comparison_actions"] += 1
                    tool_result = comparison_blocker
                    self._learn_workflow_from_step(runtime_state, action, tool_result)
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                if _should_skip_repeated_evidence_action(action, observation, runtime_state):
                    runtime_state["skipped_repeated_evidence_actions"] += 1
                    if (
                        _workflow_spec_requires_detailed_comparison(runtime_state)
                        and not runtime_state.get("detailed_comparison_done")
                    ):
                        tool_result = (
                            "跳过重复证据检查：本题已经打开/查看过产物证据入口。"
                            "下一步不要再调用 inspect_artifacts/open_model_compare，也不要反复找并排对比按钮；"
                            "必须先使用 record_visual_comparison 逐项记录布局、色彩、素材、细节四个维度差异。"
                        )
                    else:
                        tool_result = (
                            "跳过重复证据检查：本题已经打开/查看过产物证据入口。"
                            "下一步不要再调用 inspect_artifacts/open_model_compare，也不要反复找并排对比按钮；"
                            "应直接按右侧字段填写 Step 2 总体判断与备注、Step 3 四维度理由。"
                        )
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                comparison_record_blocker = _record_visual_comparison_blocker(action, runtime_state)
                if comparison_record_blocker:
                    tool_result = comparison_record_blocker
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                reason_length_blocker = _reason_length_blocker(action, observation, runtime_state)
                if reason_length_blocker:
                    runtime_state["skipped_overlong_reason_actions"] += 1
                    tool_result = reason_length_blocker
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                if _should_skip_repeated_prompt_action(action, runtime_state):
                    runtime_state["skipped_repeated_prompt_actions"] += 1
                    tool_result = (
                        "跳过重复操作：运行记忆显示已经成功点击过“我已阅读 Prompt”。"
                        "页面里的“阅读 Prompt 后将解锁右侧组件”只是说明文案，不能再据此重复解锁；"
                        "下一步应直接操作 Step 1.5 页面用途、Step 2 总体判断与备注等右侧字段。"
                    )
                else:
                    try:
                        tool_result = browser.execute(action["tool"], action.get("args", {}))
                        if self.wait_for_login:
                            login_result = browser.wait_for_manual_login(
                                timeout_seconds=self.login_timeout_seconds,
                                check_interval_seconds=self.login_check_interval_seconds,
                            )
                            if "检测到登录完成" in login_result:
                                tool_result = f"{tool_result}\n{login_result}"
                    except Exception as exc:
                        # 工具失败也记录为 observation，让模型下一轮有机会改 selector 或换策略。
                        tool_result = f"工具错误: {type(exc).__name__}: {exc}"
                _update_runtime_state(runtime_state, action, tool_result, observation)
                self._learn_workflow_from_step(runtime_state, action, tool_result)
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)

        return RunResult(
            final_answer=f"达到最大步数 max_steps={self.config.max_steps} 后停止。",
            steps=steps,
            last_observation=observation,
        )

    def browser_is_open(self) -> bool:
        """后端用于判断当前 agent 是否还保留着可继续操作的页面。"""
        return self.active_browser_session is not None and self.active_browser_session.is_open

    def close_active_browser(self) -> None:
        """关闭后端保留的浏览器页面。"""
        if self.active_browser_session is not None:
            self.active_browser_session.close()
            self.active_browser_session = None

    def revise_current_page(
        self,
        *,
        feedback: str,
        original_answer: str = "",
        revised_answer: str = "",
        learned_rule: str = "",
        max_steps: int = 6,
    ) -> RunResult:
        """基于用户纠偏，在当前未关闭的标注页面上重新调整答案字段。"""
        browser = self.active_browser_session
        if browser is None or not browser.is_open:
            raise RuntimeError("当前运行没有可继续操作的浏览器页面。")

        current_url = browser.current_url
        workflow_spec = self.workflow_spec_store.load_for_url(current_url)
        workflow_memory = self.workflow_memory_store.load(current_url) if self.use_workflow_memory else None
        runtime_state: dict[str, Any] = {
            "prompt_read_confirmed": True,
            "skipped_repeated_prompt_actions": 0,
            "evidence_inspected": True,
            "detailed_comparison_done": True,
            "visual_comparison_summary": _correction_summary(feedback, learned_rule),
            "skipped_uninspected_answer_actions": 0,
            "skipped_unchecked_comparison_actions": 0,
            "skipped_repeated_evidence_actions": 0,
            "skipped_overlong_reason_actions": 0,
            "allow_submit": False,
            "workflow_spec": workflow_spec,
            "workflow_memory": workflow_memory,
        }

        self._revision_round += 1
        step_base = 900 + self._revision_round * 100
        steps: list[AgentStep] = []
        observation = browser.observe(step=step_base)
        task = _build_correction_task(
            feedback=feedback,
            original_answer=original_answer,
            revised_answer=revised_answer,
            learned_rule=learned_rule,
        )
        self._append_trace(
            {
                "step": step_base,
                "event": "correction_start",
                "feedback": feedback,
                "revised_answer": revised_answer,
                "learned_rule": learned_rule,
                "screenshot": str(observation.screenshot_path),
                "url": observation.url,
            }
        )

        for offset in range(1, max(1, max_steps) + 1):
            step_index = step_base + offset
            history = self._format_history(steps)
            observation_text = self._with_runtime_notes(observation.to_prompt_text(), runtime_state)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                build_user_message(
                    question=task,
                    history=history,
                    observation=observation_text,
                    screenshot_path=observation.screenshot_path,
                    use_vision=self.config.use_vision,
                ),
            ]
            try:
                response = self.llm.complete(messages)
            except Exception as exc:
                self._append_trace(
                    {
                        "step": step_index,
                        "event": "correction_llm_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "screenshot": str(observation.screenshot_path),
                    }
                )
                return RunResult(
                    final_answer=f"纠偏时 LLM 调用失败: {type(exc).__name__}: {exc}",
                    steps=steps,
                    last_observation=observation,
                )

            try:
                thought, action = parse_react_response(response.text)
            except Exception as exc:
                thought = "纠偏时模型输出的动作格式无法解析。"
                action = {"tool": "parse_error", "args": {}, "raw": response.text}
                tool_result = f"模型动作解析错误: {type(exc).__name__}: {exc}"
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            if action["tool"] == "finish":
                if action.get("_source") != "finish_bracket":
                    tool_result = "拒绝结束：finish 必须使用 Finish[最终答案] 格式，不能作为 JSON 工具调用。"
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                self._append_trace(
                    {
                        "step": step_index,
                        "event": "correction_finish",
                        "thought": thought,
                        "action": action,
                        "screenshot": str(observation.screenshot_path),
                    }
                )
                return RunResult(
                    final_answer=str(action["args"]["answer"]),
                    steps=steps,
                    last_observation=observation,
                )

            if _is_submit_action(action, observation):
                tool_result = "已阻止纠偏自动提交：纠偏只允许修改页面答案字段，不能点击提交或继续下一题。"
            else:
                reason_length_blocker = _reason_length_blocker(action, observation, runtime_state)
                if reason_length_blocker:
                    runtime_state["skipped_overlong_reason_actions"] += 1
                    tool_result = reason_length_blocker
                else:
                    try:
                        tool_result = browser.execute(action["tool"], action.get("args", {}))
                    except Exception as exc:
                        tool_result = f"工具错误: {type(exc).__name__}: {exc}"

            _update_runtime_state(runtime_state, action, tool_result, observation)
            observation = browser.observe(step=step_index)
            agent_step = AgentStep(
                index=step_index,
                thought=thought,
                action=action,
                tool_result=tool_result,
                screenshot_path=observation.screenshot_path,
            )
            steps.append(agent_step)
            self._append_step_trace(step_index, thought, action, tool_result, observation)

        return RunResult(
            final_answer=f"纠偏回合达到最大步数 max_steps={max_steps} 后停止，请人工复核页面。",
            steps=steps,
            last_observation=observation,
        )

    def submit_current_page_and_continue(
        self,
        *,
        task: str,
        max_steps: int | None = None,
    ) -> RunResult:
        """人工确认提交当前题后，在同一个浏览器会话里继续完成下一题。"""
        browser = self.active_browser_session
        if browser is None or not browser.is_open:
            raise RuntimeError("当前运行没有可继续操作的浏览器页面。")

        submit_result = browser.submit_current_task()
        if self.wait_for_login:
            login_result = browser.wait_for_manual_login(
                timeout_seconds=self.login_timeout_seconds,
                check_interval_seconds=self.login_check_interval_seconds,
            )
            if "检测到登录完成" in login_result:
                submit_result = f"{submit_result}\n{login_result}"

        self._revision_round += 1
        step_base = 900 + self._revision_round * 100
        local_max_steps = max_steps or self.config.max_steps
        observation = browser.observe(step=step_base)
        workflow_spec = self.workflow_spec_store.load_for_url(observation.url)
        workflow_memory = self.workflow_memory_store.load(observation.url) if self.use_workflow_memory else None
        runtime_state: dict[str, Any] = {
            "prompt_read_confirmed": False,
            "skipped_repeated_prompt_actions": 0,
            "evidence_inspected": False,
            "detailed_comparison_done": False,
            "visual_comparison_summary": "",
            "skipped_uninspected_answer_actions": 0,
            "skipped_unchecked_comparison_actions": 0,
            "skipped_repeated_evidence_actions": 0,
            "skipped_overlong_reason_actions": 0,
            "allow_submit": False,
            "workflow_spec": workflow_spec,
            "workflow_memory": workflow_memory,
        }
        self._append_trace(
            {
                "step": step_base,
                "event": "manual_submit_and_continue",
                "tool_result": submit_result,
                "screenshot": str(observation.screenshot_path),
                "url": observation.url,
            }
        )

        steps: list[AgentStep] = []
        continuation_task = _build_continue_task(task)
        for offset in range(1, local_max_steps + 1):
            step_index = step_base + offset
            history = self._format_history(steps)
            observation_text = self._with_runtime_notes(observation.to_prompt_text(), runtime_state)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                build_user_message(
                    question=continuation_task,
                    history=history,
                    observation=observation_text,
                    screenshot_path=observation.screenshot_path,
                    use_vision=self.config.use_vision,
                ),
            ]
            try:
                response = self.llm.complete(messages)
            except Exception as exc:
                self._append_trace(
                    {
                        "step": step_index,
                        "event": "continue_llm_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "screenshot": str(observation.screenshot_path),
                    }
                )
                return RunResult(
                    final_answer=(
                        f"继续下一题时 LLM 调用失败: {type(exc).__name__}: {exc}\n"
                        "请检查 .env 中的 LLM_MODEL_ID、LLM_BASE_URL，以及该模型是否有权限。"
                    ),
                    steps=steps,
                    last_observation=observation,
                )

            try:
                thought, action = parse_react_response(response.text)
            except Exception as exc:
                thought = "继续下一题时模型输出的动作格式无法解析。"
                action = {"tool": "parse_error", "args": {}, "raw": response.text}
                tool_result = f"模型动作解析错误: {type(exc).__name__}: {exc}"
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            if action["tool"] == "finish":
                if action.get("_source") != "finish_bracket":
                    tool_result = "拒绝结束：finish 必须使用 Finish[最终答案] 格式，不能作为 JSON 工具调用。"
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                finish_blocker = _finish_blocker(observation, runtime_state)
                if finish_blocker:
                    tool_result = f"拒绝结束：当前页面仍有未完成迹象：{finish_blocker}"
                    observation = browser.observe(step=step_index)
                    agent_step = AgentStep(
                        index=step_index,
                        thought=thought,
                        action=action,
                        tool_result=tool_result,
                        screenshot_path=observation.screenshot_path,
                    )
                    steps.append(agent_step)
                    self._append_step_trace(step_index, thought, action, tool_result, observation)
                    continue
                self._append_trace(
                    {
                        "step": step_index,
                        "event": "continue_finish",
                        "thought": thought,
                        "action": action,
                        "screenshot": str(observation.screenshot_path),
                    }
                )
                return RunResult(
                    final_answer=str(action["args"]["answer"]),
                    steps=steps,
                    last_observation=observation,
                )

            if _is_submit_action(action, observation):
                tool_result = (
                    "已阻止自动提交：下一题也需要先停下等待人工复核。"
                    "如需提交并继续，请使用前端“提交并继续下一题”按钮。"
                )
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                return RunResult(
                    final_answer=tool_result,
                    steps=steps,
                    last_observation=observation,
                )

            if (
                _is_answer_action(action, observation)
                and (
                    _requires_evidence_inspection(observation)
                    or _workflow_spec_requires_evidence(runtime_state)
                )
                and not runtime_state.get("evidence_inspected")
            ):
                runtime_state["skipped_uninspected_answer_actions"] += 1
                tool_result = (
                    "已阻止直接标注：当前页面存在可检查的产物/证据入口，但还没有先查看证据。"
                    "不能只根据外层标注页、缩略图或页面框架下判断；下一步请先使用 inspect_artifacts，"
                    "查看当前任务真正需要评估的产物/预览/链接/对比/详情后，再填写结论或理由。"
                )
                self._learn_workflow_from_step(runtime_state, action, tool_result)
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            comparison_blocker = _detailed_comparison_blocker(action, observation, runtime_state)
            if comparison_blocker:
                runtime_state["skipped_unchecked_comparison_actions"] += 1
                tool_result = comparison_blocker
                self._learn_workflow_from_step(runtime_state, action, tool_result)
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            if _should_skip_repeated_evidence_action(action, observation, runtime_state):
                runtime_state["skipped_repeated_evidence_actions"] += 1
                tool_result = (
                    "跳过重复证据检查：本题已经打开/查看过产物证据入口。"
                    "下一步应继续逐项比较或直接填写右侧判断和理由字段。"
                )
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            comparison_record_blocker = _record_visual_comparison_blocker(action, runtime_state)
            if comparison_record_blocker:
                tool_result = comparison_record_blocker
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            reason_length_blocker = _reason_length_blocker(action, observation, runtime_state)
            if reason_length_blocker:
                runtime_state["skipped_overlong_reason_actions"] += 1
                tool_result = reason_length_blocker
                observation = browser.observe(step=step_index)
                agent_step = AgentStep(
                    index=step_index,
                    thought=thought,
                    action=action,
                    tool_result=tool_result,
                    screenshot_path=observation.screenshot_path,
                )
                steps.append(agent_step)
                self._append_step_trace(step_index, thought, action, tool_result, observation)
                continue

            if _should_skip_repeated_prompt_action(action, runtime_state):
                runtime_state["skipped_repeated_prompt_actions"] += 1
                tool_result = (
                    "跳过重复操作：当前题已经成功点击过“我已阅读 Prompt”。"
                    "下一步应继续操作右侧答题字段。"
                )
            else:
                try:
                    tool_result = browser.execute(action["tool"], action.get("args", {}))
                    if self.wait_for_login:
                        login_result = browser.wait_for_manual_login(
                            timeout_seconds=self.login_timeout_seconds,
                            check_interval_seconds=self.login_check_interval_seconds,
                        )
                        if "检测到登录完成" in login_result:
                            tool_result = f"{tool_result}\n{login_result}"
                except Exception as exc:
                    tool_result = f"工具错误: {type(exc).__name__}: {exc}"

            _update_runtime_state(runtime_state, action, tool_result, observation)
            self._learn_workflow_from_step(runtime_state, action, tool_result)
            observation = browser.observe(step=step_index)
            agent_step = AgentStep(
                index=step_index,
                thought=thought,
                action=action,
                tool_result=tool_result,
                screenshot_path=observation.screenshot_path,
            )
            steps.append(agent_step)
            self._append_step_trace(step_index, thought, action, tool_result, observation)

        return RunResult(
            final_answer=f"继续下一题达到最大步数 max_steps={local_max_steps} 后停止，请人工复核页面。",
            steps=steps,
            last_observation=observation,
        )

    @staticmethod
    def _format_history(steps: list[AgentStep]) -> str:
        """把最近几轮动作整理成简短历史，反馈给模型做连续决策。"""
        if not steps:
            return ""
        recent = steps[-6:]
        lines = []
        for step in recent:
            lines.append(
                f"{step.index}. 思考: {step.thought}\n"
                f"   动作: {json.dumps(step.action, ensure_ascii=False)}\n"
                f"   观察: {step.tool_result}\n"
                f"   截图: {step.screenshot_path}"
            )
        return "\n".join(lines)

    @staticmethod
    def _with_runtime_notes(observation_text: str, runtime_state: dict[str, Any]) -> str:
        """把确定的运行状态放在观察最前面，避免模型被页面残留提示文案带偏。"""
        notes: list[str] = []
        if not runtime_state.get("allow_submit"):
            notes.append(
                "自动提交保护已启用：禁止点击“提交”“继续下一题”等最终提交按钮。"
                "完成可填写项后应使用 Finish 说明已填写完成，等待人工复核提交。"
            )
        if runtime_state.get("prompt_read_confirmed"):
            notes.append(
                "已确认点击过“我已阅读 Prompt”；右侧组件应视为已解锁。"
                "如果页面仍显示“阅读 Prompt 后将解锁右侧组件”或“请展开 prompt”，"
                "把它当作说明/残留提示，不要再重复点击阅读确认。"
            )
        if runtime_state.get("evidence_inspected"):
            notes.append(
                "已检查过当前题的产物/证据入口；后续选择和理由应基于证据里的真实细节，"
                "不要只复述外层标注页或缩略图的整体观感。"
            )
            if (
                _workflow_spec_requires_detailed_comparison(runtime_state)
                and not runtime_state.get("detailed_comparison_done")
            ):
                notes.append(
                    "逐项比较未完成：在选择 A/B/基本相当或填写总体备注、四维度理由前，"
                    "必须先使用 record_visual_comparison，分别记录布局与信息层级、色彩与排版、"
                    "图像图标素材、一致性与细节精致度的 A/B 具体差异。"
                )
            elif runtime_state.get("detailed_comparison_done"):
                summary = str(runtime_state.get("visual_comparison_summary") or "").strip()
                if summary:
                    notes.append("已完成逐项比较记录，后续判断和理由必须贴合这份记录: " + summary)
        else:
            notes.append(
                "证据检查未完成：如果页面有预览、网站链接、并排对比、视频播放、详情页或运行结果等入口，"
                "在打分、选择结论或填写理由前，必须先使用 inspect_artifacts 查看真实产物。"
            )
        skipped = int(runtime_state.get("skipped_repeated_prompt_actions") or 0)
        if skipped:
            notes.append(f"已拦截 {skipped} 次重复阅读 Prompt 操作；下一步必须继续填写右侧字段。")
        skipped_answers = int(runtime_state.get("skipped_uninspected_answer_actions") or 0)
        if skipped_answers:
            notes.append(
                f"已拦截 {skipped_answers} 次未查看证据就直接标注的动作；"
                "下一步必须先 inspect_artifacts。"
            )
        skipped_comparison = int(runtime_state.get("skipped_unchecked_comparison_actions") or 0)
        if skipped_comparison:
            notes.append(
                f"已拦截 {skipped_comparison} 次未逐项比较就直接判断/填理由的动作；"
                "下一步必须先 record_visual_comparison。"
            )
        skipped_evidence = int(runtime_state.get("skipped_repeated_evidence_actions") or 0)
        if skipped_evidence:
            if (
                _workflow_spec_requires_detailed_comparison(runtime_state)
                and not runtime_state.get("detailed_comparison_done")
            ):
                notes.append(
                    f"已跳过 {skipped_evidence} 次重复证据检查；"
                    "下一步必须先 record_visual_comparison，而不是直接填写判断和理由字段。"
                )
            else:
                notes.append(
                    f"已跳过 {skipped_evidence} 次重复证据检查；"
                    "下一步必须直接填写右侧判断和理由字段。"
                )
        skipped_long_reasons = int(runtime_state.get("skipped_overlong_reason_actions") or 0)
        if skipped_long_reasons:
            notes.append(
                f"已拦截 {skipped_long_reasons} 次不符合硬约束的理由填写；"
                f"理由字段必须严格遵守理由风格文件：{_reason_constraints_text(runtime_state)}。"
            )
        workflow_spec = runtime_state.get("workflow_spec")
        workflow_spec_text = workflow_spec.to_prompt_text() if workflow_spec else ""
        workflow_memory = runtime_state.get("workflow_memory")
        workflow_text = workflow_memory.to_prompt_text() if workflow_memory else ""
        if not notes:
            prefix = ""
        else:
            prefix = "运行记忆/已确认事实:\n- " + "\n- ".join(notes) + "\n\n"
        if workflow_spec_text:
            prefix += "人工预设做题流程:\n" + workflow_spec_text + "\n\n"
        if workflow_text:
            prefix += "队列级页面流程记忆:\n" + workflow_text + "\n\n"
        return prefix + observation_text

    def _learn_workflow_from_step(
        self,
        runtime_state: dict[str, Any],
        action: dict[str, Any],
        tool_result: str,
    ) -> None:
        """把本轮验证过的页面操作沉淀到队列级记忆。"""
        if not self.use_workflow_memory:
            return
        workflow_memory = runtime_state.get("workflow_memory")
        if workflow_memory is None:
            return
        self.workflow_memory_store.learn_from_step(workflow_memory, action, tool_result)

    def _append_trace(self, record: dict[str, Any]) -> None:
        """以 JSONL 形式记录轨迹，便于后续审计 agent 做过什么。"""
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _append_step_trace(
        self,
        step_index: int,
        thought: str,
        action: dict[str, Any],
        tool_result: str,
        observation: BrowserObservation,
    ) -> None:
        self._append_trace(
            {
                "step": step_index,
                "thought": thought,
                "action": action,
                "tool_result": tool_result,
                "screenshot": str(observation.screenshot_path),
                "url": observation.url,
                "form_fields": observation.form_fields[:40],
                "elements": observation.elements[:40],
            }
        )


def _build_correction_task(
    *,
    feedback: str,
    original_answer: str,
    revised_answer: str,
    learned_rule: str,
) -> str:
    """把用户纠偏整理成一次只修改当前页面答案的 ReAct 任务。"""
    parts = [
        "用户正在人工复核当前标注页，并指出你上一次填写的答案需要修正。",
        "请基于当前浏览器页面、用户纠偏和已有标注规则，重新调整页面中已经填写的结论和理由字段。",
        "只修改需要改的字段，不要点击提交、继续下一题、暂存、重置或关闭页面。",
        "如果用户已经给出修正后的答案，要优先按修正后的答案调整页面。",
        "如果用户只指出问题，没有给出完整答案，就根据纠偏点重新判断并修改相关字段。",
        "理由字段仍必须遵守外部手册和理由风格硬约束。",
        f"用户指出的不合理之处：{feedback.strip()}",
    ]
    if original_answer.strip():
        parts.append(f"上一次 agent 的结果：{original_answer.strip()}")
    if revised_answer.strip():
        parts.append(f"用户修正后的答案：{revised_answer.strip()}")
    if learned_rule.strip():
        parts.append(f"可复用经验：{learned_rule.strip()}")
    parts.append("完成页面字段修改后，使用 Finish[已按用户纠偏修改页面，等待人工复核提交]。")
    return "\n".join(parts)


def _correction_summary(feedback: str, learned_rule: str) -> str:
    rule = learned_rule.strip() or feedback.strip()
    return f"人工纠偏要求: {rule}" if rule else "人工纠偏要求: 按用户反馈修正当前页面答案"


def _build_continue_task(task: str) -> str:
    """提交上一题后，用同一任务说明继续处理新题。"""
    return (
        "用户刚刚在前端确认提交了上一题，现在浏览器应处于下一题或正在进入下一题。\n"
        "请把当前页面当成一题全新的标注任务，从页面现状重新阅读 Prompt、检查产物证据、逐项比较并填写答案。\n"
        "不要沿用上一题的判断、理由或选项，只能复用队列操作流程和外部规则。\n"
        "完成当前新题填写后，不要点击提交或继续下一题，使用 Finish 说明等待人工复核提交。\n"
        f"原始任务说明：{task}"
    )


def parse_react_response(text: str) -> tuple[str, dict[str, Any]]:
    """解析模型输出，兼容 JSON 工具调用和 Finish[...] 两种动作。"""
    thought = _extract_thought(text)
    action_text = _extract_action(text)

    finish_match = re.search(r"Finish\[(.*)\]\s*$", action_text, flags=re.DOTALL)
    if finish_match:
        return thought, {
            "tool": "finish",
            "args": {"answer": finish_match.group(1).strip()},
            "_source": "finish_bracket",
        }

    json_text = _extract_json_object(action_text)
    if not json_text:
        raise ValueError(f"无法在 LLM 响应中找到 JSON 动作:\n{text}")

    action = json.loads(json_text)
    if not isinstance(action, dict) or "tool" not in action:
        raise ValueError(f"无效的动作对象: {action!r}")
    action = _normalize_action(action)
    if not isinstance(action["args"], dict):
        raise ValueError(f"动作 args 必须是对象: {action!r}")
    return thought, action


def _normalize_action(action: dict[str, Any]) -> dict[str, Any]:
    """容错模型把 selector/id/text 等参数放在顶层而不是 args 里的情况。"""
    normalized = dict(action)
    args = normalized.get("args")
    if not isinstance(args, dict):
        args = {}
    for key in (
        "selector",
        "id",
        "text",
        "label",
        "option",
        "url",
        "key",
        "pixels",
        "seconds",
        "exact",
        "page_purpose",
        "layout",
        "color_typography",
        "image_material",
        "consistency_detail",
        "same_decision_check",
    ):
        if key in normalized and key not in args:
            args[key] = normalized[key]
    normalized["args"] = args
    normalized.setdefault("_source", "json")
    return normalized


def _finish_blocker(observation: BrowserObservation, runtime_state: dict[str, Any] | None = None) -> str | None:
    """根据页面可见文本做保守校验，避免模型过早宣布标注完成。"""
    text = observation.text_excerpt
    runtime_state = runtime_state or {}
    prompt_read_confirmed = bool(runtime_state.get("prompt_read_confirmed"))
    evidence_inspected = bool(runtime_state.get("evidence_inspected"))
    blockers = [
        "请选择",
        "至少 20 字",
        "当前已填写 0 / 20 字",
        "必填",
    ]
    if not prompt_read_confirmed:
        blockers.extend(
            [
                "请先阅读 Prompt",
                "请展开 prompt",
                "未阅读",
            ]
        )
    for blocker in blockers:
        if blocker in text:
            return blocker
    if (
        not evidence_inspected
        and (
            _requires_evidence_inspection(observation)
            or _workflow_spec_requires_evidence(runtime_state)
        )
    ):
        return "尚未查看当前题的产物/证据入口"
    if (
        evidence_inspected
        and _workflow_spec_requires_detailed_comparison(runtime_state)
        and not runtime_state.get("detailed_comparison_done")
    ):
        return "尚未完成 A/B 四维度逐项比较"
    return None


def _update_runtime_state(
    runtime_state: dict[str, Any],
    action: dict[str, Any],
    tool_result: str,
    observation: BrowserObservation | None = None,
) -> None:
    """从已执行动作中提取确定事实，形成比 LLM 历史更稳定的运行记忆。"""
    if tool_result.startswith("工具错误"):
        return
    if _is_prompt_read_action(action):
        runtime_state["prompt_read_confirmed"] = True
    if _is_evidence_inspection_action(action, observation):
        runtime_state["evidence_inspected"] = True
    if str(action.get("tool") or "") == "record_visual_comparison":
        runtime_state["detailed_comparison_done"] = True
        runtime_state["visual_comparison_summary"] = _format_visual_comparison_summary(action)


def _should_skip_repeated_prompt_action(action: dict[str, Any], runtime_state: dict[str, Any]) -> bool:
    """已确认读过 Prompt 后，阻止模型被页面说明文案带偏而重复点击。"""
    return bool(runtime_state.get("prompt_read_confirmed")) and _is_prompt_read_action(action)


def _should_skip_repeated_evidence_action(
    action: dict[str, Any],
    observation: BrowserObservation,
    runtime_state: dict[str, Any],
) -> bool:
    """已经检查过证据后，不再让模型把步数耗在重复打开对比/预览上。"""
    return bool(runtime_state.get("evidence_inspected")) and _is_evidence_inspection_action(action, observation)


def _is_submit_action(action: dict[str, Any], observation: BrowserObservation) -> bool:
    """识别会提交/进入下一题的动作，默认在执行前拦截。"""
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    tool = str(action.get("tool", ""))
    raw_text = " ".join(
        str(args.get(key) or "")
        for key in ("id", "text", "selector", "label", "option")
    )
    normalized = re.sub(r"\s+", "", raw_text).lower()

    submit_words = ("提交", "继续下一题", "submit")
    if any(word.lower() in normalized for word in submit_words):
        return tool in {"click", "click_text", "click_element", "press"}

    if tool == "click_element":
        element_id = str(args.get("id") or "")
        for element in observation.elements:
            if str(element.get("id") or "") != element_id:
                continue
            summary = str(element.get("summary") or "")
            text = str(element.get("text") or "")
            label = str(element.get("label") or "")
            combined = re.sub(r"\s+", "", summary + text + label).lower()
            return any(word.lower() in combined for word in submit_words)
    return False


def _is_answer_action(action: dict[str, Any], observation: BrowserObservation) -> bool:
    """识别会直接写入标注结论/理由/评分的动作，用于强制先看证据。"""
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    tool = str(action.get("tool", ""))
    raw_text = " ".join(
        str(args.get(key) or "")
        for key in ("id", "text", "selector", "label", "option")
    )
    normalized = re.sub(r"\s+", "", raw_text).lower()

    if tool in {
        "inspect_artifacts",
        "open_model_compare",
        "close_overlay",
        "goto",
        "wait",
        "screenshot",
        "scroll",
        "press",
    }:
        return False
    if _is_prompt_read_action(action):
        return False

    answer_words = (
        "a更美",
        "b更美",
        "a更好",
        "b更好",
        "基本相当",
        "相当",
        "更优",
        "更差",
        "评分",
        "打分",
        "得分",
        "等级",
        "评价",
        "结论",
        "不废弃",
        "此题废弃",
        "是否废弃",
        "总体判断",
        "总体备注",
        "备注",
        "理由",
        "判断",
        "是否",
        "通过",
        "不通过",
        "合格",
        "不合格",
        "四维度理由",
        "布局与信息层级",
        "布局主次",
        "色彩与排版",
        "配色",
        "图像、图标",
        "素材质量",
        "素材完整性",
        "一致性",
        "细节精致",
    )
    metadata_words = (
        "页面用途",
        "页面类型",
        "任务类型",
        "标签分类",
        "分类",
        "prompt",
    )
    if any(word in normalized for word in metadata_words) and not any(
        word in normalized for word in answer_words
    ):
        return False

    if any(word in normalized for word in answer_words):
        return tool in {
            "click",
            "click_text",
            "click_element",
            "fill",
            "fill_element",
            "fill_field_by_label",
            "choose_radio_by_label",
        }

    if tool in {"fill", "fill_element", "fill_field_by_label"} and "textarea" in normalized:
        return True
    if tool == "choose_radio_by_label":
        return True

    if tool == "click_element":
        element_id = str(args.get("id") or "")
        for element in observation.elements:
            if str(element.get("id") or "") != element_id:
                continue
            combined = _normalize_observation_item(element)
            return any(word in combined for word in answer_words)
    if tool == "fill_element":
        element_id = str(args.get("id") or "")
        for field in observation.form_fields:
            if str(field.get("id") or "") != element_id:
                continue
            combined = _normalize_observation_item(field)
            return "textarea" in combined or any(word in combined for word in answer_words)
    return False


def _reason_length_blocker(
    action: dict[str, Any],
    observation: BrowserObservation,
    runtime_state: dict[str, Any],
) -> str | None:
    """理由类字段采用硬门禁，避免模型把手册/风格要求当成软建议。"""
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    tool = str(action.get("tool", ""))
    if tool not in {"fill", "fill_element", "fill_field_by_label"}:
        return None

    text = str(args.get("text") or "")
    if not text:
        return None
    field_text = _fill_target_text(action, observation)
    if not _looks_like_reason_field(field_text):
        return None
    is_discard_reason = _looks_like_discard_reason_field(field_text)

    for forbidden in _reason_forbidden_terms(runtime_state):
        if forbidden and forbidden in text:
            return (
                f"已阻止填写不符合手册/风格文件的理由：文本包含“{forbidden}”。"
                "请改写为截图中可见的具体依据，不要使用被限制的套话或脱离截图的功能判断。"
            )
    conclusion_blocker = _reason_conclusion_phrase(text)
    if conclusion_blocker:
        return (
            f"已阻止填写把结论写进原因字段的文本：包含“{conclusion_blocker}”。"
            "理由字段只写原因和可见依据，不写“这题相当/我选A/我偏B/A更美/B更好”等最终选择。"
        )

    punctuation_blocker = _reason_disallowed_punctuation(text)
    if punctuation_blocker:
        return (
            f"已阻止填写不符合理由风格的文本：包含不允许的标点“{punctuation_blocker}”。"
            "理由字段标点只允许逗号，不要使用句号、顿号、分号、冒号、括号或引号。"
        )

    compact_len = _non_space_length(text)
    limits = _reason_length_limits(runtime_state, field_text)
    page_min_len = _page_reason_min_length(observation)
    if limits is None and page_min_len is None:
        return None
    if limits is None:
        min_len = page_min_len or 0
        max_len = min_len + 4
    else:
        min_len, max_len = limits
        if page_min_len is not None:
            min_len = max(min_len, page_min_len)
            if min_len > max_len:
                max_len = min_len

    if min_len <= compact_len <= max_len:
        return None

    if compact_len < min_len:
        return (
            f"已阻止填写过短理由：当前文本 {compact_len} 个非空字符，低于硬约束要求的 {min_len} 字。"
            f"请改写为 {min_len}-{max_len} 个非空字符，短句、保留一个核心可见依据。"
        )
    if is_discard_reason:
        return (
            f"已阻止填写过长废弃原因：当前文本 {compact_len} 个非空字符，超过建议上限 {max_len} 字。"
            f"请压缩到 {max_len} 字以内，只写最直接的废弃点。"
        )
    return (
        f"已阻止填写过长理由：当前文本 {compact_len} 个非空字符，超过硬约束要求的 {max_len} 字上限。"
        f"请压缩为 {min_len}-{max_len} 个非空字符，只保留一个核心可见依据，不要展开解释。"
    )


def _reason_length_limits(runtime_state: dict[str, Any], field_text: str | None = None) -> tuple[int, int] | None:
    workflow_spec = runtime_state.get("workflow_spec")
    if workflow_spec is None or not hasattr(workflow_spec, "reason_length_limits"):
        return None
    return workflow_spec.reason_length_limits(field_text)


def _page_reason_min_length(observation: BrowserObservation) -> int | None:
    text = observation.text_excerpt
    values: list[int] = []
    for pattern in (r"至少\s*(\d+)\s*字", r"/\s*(\d+)\s*字"):
        values.extend(int(value) for value in re.findall(pattern, text))
    return max(values) if values else None


def _reason_forbidden_terms(runtime_state: dict[str, Any]) -> tuple[str, ...]:
    workflow_spec = runtime_state.get("workflow_spec")
    if workflow_spec is None:
        return ()
    terms: list[str] = []
    if hasattr(workflow_spec, "reason_discouraged_terms"):
        terms.extend(workflow_spec.reason_discouraged_terms())
    if hasattr(workflow_spec, "manual_forbidden_reason_terms"):
        terms.extend(workflow_spec.manual_forbidden_reason_terms())
    return tuple(dict.fromkeys(term for term in terms if term))


def _reason_conclusion_phrase(text: str) -> str | None:
    normalized = re.sub(r"\s+", "", text).lower()
    patterns = (
        r"这题(?:选)?相当",
        r"这题我?(?:会)?选[ab]",
        r"我(?:会)?选[ab]",
        r"我(?:会)?偏[ab]",
        r"(?:^|，|。|；|,|;)[ab](?:更美|更好|更优|胜出)",
        r"基本相当",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return match.group(0)
    return None


def _reason_disallowed_punctuation(text: str) -> str | None:
    """理由字段只允许中英文逗号，句号和其它标点都拦截。"""
    allowed = {"，", ","}
    for char in text:
        if char in allowed:
            continue
        if unicodedata.category(char).startswith("P"):
            return char
    return None


def _reason_constraints_text(runtime_state: dict[str, Any]) -> str:
    pieces: list[str] = []
    limits = _reason_length_limits(runtime_state)
    if limits:
        pieces.append(f"{limits[0]}-{limits[1]} 个非空字符")
    terms = _reason_forbidden_terms(runtime_state)
    if terms:
        pieces.append("禁用/限制词: " + "、".join(terms[:12]))
    pieces.append("只允许使用逗号作为标点，不写句号，只写截图可见依据，不写最终选择")
    return "；".join(pieces)


def _fill_target_text(action: dict[str, Any], observation: BrowserObservation) -> str:
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    tool = str(action.get("tool", ""))
    raw = " ".join(
        str(args.get(key) or "")
        for key in ("id", "selector", "label")
    )
    if tool == "fill_element":
        element_id = str(args.get("id") or "")
        for item in [*observation.form_fields, *observation.elements]:
            if str(item.get("id") or "") == element_id:
                raw += " " + _normalize_observation_item(item)
                break
    return raw


def _looks_like_reason_field(text: str) -> bool:
    normalized = _normalize_text(text)
    reason_field_words = (
        "总体备注",
        "总体判断",
        "布局主次",
        "布局与信息层级",
        "配色",
        "字体",
        "色彩与排版",
        "素材完整性",
        "素材质量",
        "图像",
        "图标",
        "一致性",
        "细节精致",
        "理由",
        "废弃原因",
        "废弃理由",
        "废弃说明",
        "无效原因",
        "textarea",
    )
    return any(word in normalized for word in reason_field_words)


def _looks_like_discard_reason_field(text: str) -> bool:
    normalized = _normalize_text(text)
    return ("废弃" in normalized or "无效" in normalized) and any(
        word in normalized
        for word in ("原因", "理由", "说明", "备注", "textarea")
    )


def _non_space_length(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _requires_evidence_inspection(observation: BrowserObservation) -> bool:
    """页面同时存在证据入口和标注区时，要求先检查真实产物。"""
    page_text = _normalize_text(observation.text_excerpt)
    combined_items = page_text + " " + " ".join(
        _normalize_observation_item(item)
        for item in [*observation.elements, *observation.form_fields]
    )
    return _has_evidence_entry(combined_items) and _has_answer_area(combined_items)


def _workflow_spec_requires_evidence(runtime_state: dict[str, Any]) -> bool:
    workflow_spec = runtime_state.get("workflow_spec")
    if workflow_spec is None:
        return False
    return bool(workflow_spec.requires_evidence_before_answer())


def _workflow_spec_requires_detailed_comparison(runtime_state: dict[str, Any]) -> bool:
    workflow_spec = runtime_state.get("workflow_spec")
    if workflow_spec is None or not hasattr(workflow_spec, "requires_detailed_comparison_before_answer"):
        return False
    return bool(workflow_spec.requires_detailed_comparison_before_answer())


def _detailed_comparison_blocker(
    action: dict[str, Any],
    observation: BrowserObservation,
    runtime_state: dict[str, Any],
) -> str | None:
    """阻止模型只放大粗看后直接打分或写理由。"""
    if not _workflow_spec_requires_detailed_comparison(runtime_state):
        return None
    if runtime_state.get("detailed_comparison_done"):
        return None
    if not runtime_state.get("evidence_inspected"):
        return None
    if not _is_judgement_or_reason_action(action, observation):
        return None
    return (
        "已阻止直接判断/填写理由：当前队列要求先逐项比较 A/B 视觉差异。"
        "请先使用 record_visual_comparison，分别记录布局与信息层级、色彩与排版、"
        "图像图标素材、一致性与细节精致度四项差异；结论检查只需说明这些差异是否足以影响整体判断，不要为了凑出好坏强行分胜负。"
    )


def _record_visual_comparison_blocker(action: dict[str, Any], runtime_state: dict[str, Any]) -> str | None:
    """校验逐项比较记录是否真的覆盖了四个维度。"""
    if str(action.get("tool") or "") != "record_visual_comparison":
        return None
    if _workflow_spec_requires_evidence(runtime_state) and not runtime_state.get("evidence_inspected"):
        return "逐项比较必须基于放大/对比证据完成。请先使用 inspect_artifacts 打开当前题真实产物。"
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    required_fields = {
        "layout": "布局与信息层级",
        "color_typography": "色彩与排版",
        "image_material": "图像、图标与素材质量",
        "consistency_detail": "一致性与细节精致度",
        "same_decision_check": "结论检查",
    }
    for key, label in required_fields.items():
        value = str(args.get(key) or "").strip()
        if _non_space_length(value) < 8:
            return f"逐项比较记录不完整：{label} 为空或过短。请在放大视图下写出 A/B 的具体可见差异。"
        if key != "same_decision_check" and not _mentions_both_sides(value):
            return f"逐项比较记录不完整：{label} 必须同时比较 A 和 B，不能只写单边或整体印象。"
    return None


def _mentions_both_sides(text: str) -> bool:
    normalized = _normalize_text(text)
    return (
        ("a" in normalized and "b" in normalized)
        or "两边" in normalized
        or "双方" in normalized
        or "二者" in normalized
    )


def _is_judgement_or_reason_action(action: dict[str, Any], observation: BrowserObservation) -> bool:
    """只拦截总体判断和理由填写，不拦截废弃判断、页面用途等前置字段。"""
    tool = str(action.get("tool", ""))
    if tool not in {"click", "click_text", "click_element", "fill", "fill_element", "fill_field_by_label", "choose_radio_by_label"}:
        return False
    combined = _action_observation_text(action, observation)
    judgement_words = (
        "a更美",
        "b更美",
        "a更好",
        "b更好",
        "基本相当",
        "相当",
        "总体判断",
        "总体备注",
        "四维度理由",
        "布局与信息层级",
        "布局主次",
        "色彩与排版",
        "配色",
        "图像、图标",
        "素材质量",
        "素材完整性",
        "一致性",
        "细节精致",
        "理由",
    )
    has_judgement_signal = any(word in combined for word in judgement_words)
    if not has_judgement_signal:
        return False
    if ("废弃" in combined or "无效" in combined) and not any(
        word in combined for word in ("总体判断", "总体备注", "四维度理由", "a更美", "b更美", "基本相当")
    ):
        return False
    if ("页面用途" in combined or "用途" in combined) and not any(
        word in combined for word in ("总体判断", "总体备注", "四维度理由", "a更美", "b更美", "基本相当", "布局", "色彩", "素材", "一致性")
    ):
        return False
    return True


def _action_observation_text(action: dict[str, Any], observation: BrowserObservation) -> str:
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    raw = " ".join(
        str(args.get(key) or "")
        for key in ("id", "text", "selector", "label", "option")
    )
    tool = str(action.get("tool", ""))
    if tool == "click_element":
        element_id = str(args.get("id") or "")
        for element in observation.elements:
            if str(element.get("id") or "") == element_id:
                raw += " " + _normalize_observation_item(element)
                break
    if tool == "fill_element":
        element_id = str(args.get("id") or "")
        for field in observation.form_fields:
            if str(field.get("id") or "") == element_id:
                raw += " " + _normalize_observation_item(field)
                break
    return _normalize_text(raw)


def _format_visual_comparison_summary(action: dict[str, Any]) -> str:
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    parts = [
        ("页面用途", args.get("page_purpose")),
        ("布局", args.get("layout")),
        ("色彩", args.get("color_typography")),
        ("素材", args.get("image_material")),
        ("细节", args.get("consistency_detail")),
        ("结论检查", args.get("same_decision_check")),
    ]
    return "；".join(f"{label}: {str(value).strip()}" for label, value in parts if str(value or "").strip())


def _is_evidence_inspection_action(
    action: dict[str, Any],
    observation: BrowserObservation | None,
) -> bool:
    """识别模型是否正在打开页面给出的产物/证据入口。"""
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    tool = str(action.get("tool", ""))
    if tool in {"inspect_artifacts", "open_model_compare"}:
        return True

    raw_text = " ".join(
        str(args.get(key) or "")
        for key in ("id", "text", "selector", "label", "option")
    )
    normalized = _normalize_text(raw_text)
    if _has_evidence_entry(normalized) and tool in {"click", "click_text"}:
        return True

    if tool == "click_element" and observation is not None:
        element_id = str(args.get("id") or "")
        for element in observation.elements:
            if str(element.get("id") or "") != element_id:
                continue
            return _has_evidence_entry(_normalize_observation_item(element))
    return False


def _has_evidence_entry(normalized_text: str) -> bool:
    evidence_words = (
        "并排放大对比",
        "放大对比",
        "对比",
        "compare",
        "预览",
        "preview",
        "查看结果",
        "运行结果",
        "查看页面",
        "打开页面",
        "详情",
        "查看详情",
        "查看产物",
        "产物",
        "网站链接",
        "网页链接",
        "打开链接",
        "播放",
        "视频",
        "play",
        "图片",
        "截图",
        "附件",
    )
    return any(word in normalized_text for word in evidence_words)


def _has_answer_area(normalized_text: str) -> bool:
    answer_area_words = (
        "答题区",
        "标注",
        "总体判断",
        "总体备注",
        "理由",
        "评分",
        "打分",
        "选择",
        "是否废弃",
        "a更美",
        "b更美",
        "基本相当",
        "通过",
        "不通过",
        "合格",
        "不合格",
    )
    return any(word in normalized_text for word in answer_area_words)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()


def _normalize_observation_item(item: dict[str, Any]) -> str:
    return _normalize_text(
        " ".join(
            str(item.get(key) or "")
            for key in (
                "summary",
                "text",
                "label",
                "placeholder",
                "aria",
                "selector",
                "type",
                "controlType",
            )
        )
    )


def _is_prompt_read_action(action: dict[str, Any]) -> bool:
    args = action.get("args", {})
    if not isinstance(args, dict):
        args = {}
    tool = str(action.get("tool", ""))
    text = str(args.get("text") or args.get("selector") or args.get("label") or "")
    normalized = re.sub(r"\s+", "", text).lower()
    if "我已阅读prompt" in normalized:
        return tool in {"click_text", "click", "click_element"}
    if "阅读prompt后将解锁" in normalized:
        return tool in {"click_text", "click"}
    return False


def _extract_thought(text: str) -> str:
    match = re.search(r"Thought:\s*(.*?)(?:\nAction:|$)", text, flags=re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def _extract_action(text: str) -> str:
    match = re.search(r"Action:\s*(.*)$", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"LLM 响应缺少 Action 段:\n{text}")
    action = match.group(1).strip()
    if action.startswith("```"):
        # 有些模型会把 JSON action 包在 Markdown 代码块里，这里做一层容错。
        action = re.sub(r"^```(?:json)?\s*", "", action)
        action = re.sub(r"\s*```$", "", action)
    return action.strip()


def _extract_json_object(text: str) -> str | None:
    """从 Action 段中截取第一个完整 JSON 对象，避免尾随解释文本影响解析。"""
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            # 追踪字符串和转义字符，避免把字符串里的大括号误当作 JSON 边界。
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
