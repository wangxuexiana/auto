from __future__ import annotations

import json
import queue
import re
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, Playwright, TimeoutError as PlaywrightTimeoutError, sync_playwright


@dataclass(frozen=True)
class BrowserObservation:
    """一次浏览器观察：截图、页面文字和可交互元素快照。"""

    url: str
    title: str
    screenshot_path: Path
    text_excerpt: str
    elements: list[dict[str, Any]]
    form_fields: list[dict[str, Any]]

    def to_prompt_text(self) -> str:
        """把页面状态压缩成适合塞进 LLM prompt 的文本。"""
        elements_text = json.dumps(self.elements[:60], ensure_ascii=False, indent=2)
        form_fields_text = json.dumps(self.form_fields[:80], ensure_ascii=False, indent=2)
        return (
            f"URL: {self.url}\n"
            f"页面标题: {self.title}\n"
            f"截图路径: {self.screenshot_path}\n"
            f"页面可见文本摘要:\n{self.text_excerpt}\n\n"
            f"当前视口表单字段:\n{form_fields_text}\n\n"
            f"当前视口可交互元素:\n{elements_text}"
        )


class BrowserSession:
    """Playwright 浏览器会话封装，给 ReAct agent 提供稳定工具接口。"""

    def __init__(
        self,
        *,
        browser_name: str = "chromium",
        headed: bool = False,
        slow_mo: int = 0,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        screenshot_dir: str | Path = "output/playwright",
        storage_state: str | Path | None = None,
        save_storage_state: str | Path | None = None,
        keep_open: bool = False,
        pause_on_keep_open: bool = True,
    ) -> None:
        self.browser_name = browser_name
        self.headed = headed
        self.slow_mo = slow_mo
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.screenshot_dir = Path(screenshot_dir)
        self.storage_state = Path(storage_state) if storage_state else None
        self.save_storage_state = Path(save_storage_state) if save_storage_state else None
        self.keep_open = keep_open
        self.pause_on_keep_open = pause_on_keep_open
        self._playwright: Playwright | None = None
        self._browser: Any = None
        self._context: Any = None
        self.page: Page | None = None
        self._element_registry: dict[str, dict[str, Any]] = {}

    def __enter__(self) -> "BrowserSession":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.keep_open and exc_type is None:
            self.save_state()
            if not self.pause_on_keep_open:
                return
            print("浏览器已保留在当前页面。按 Enter 后关闭浏览器并结束程序。")
            try:
                input()
            except EOFError:
                pass
        self.close()

    @property
    def is_open(self) -> bool:
        """判断 Playwright 会话是否仍可被后端继续操作。"""
        return self._playwright is not None and self._browser is not None and self._context is not None and self.page is not None

    @property
    def current_url(self) -> str:
        """安全返回当前页面 URL，供后端续跑和纠偏时定位队列规则。"""
        if self.page is None:
            return ""
        try:
            return self.page.url
        except Exception:
            return ""

    def start(self) -> None:
        """启动浏览器，并按需恢复登录态。"""
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self._playwright = sync_playwright().start()
        browser_factory = getattr(self._playwright, self.browser_name)
        launch_options: dict[str, Any] = {
            "headless": not self.headed,
            "slow_mo": self.slow_mo,
        }
        if self.headed and self.browser_name == "chromium":
            launch_options["args"] = [
                f"--window-size={self.viewport_width},{self.viewport_height}",
                "--start-maximized",
            ]
        self._browser = browser_factory.launch(**launch_options)
        context_options: dict[str, Any] = {
            "viewport": {"width": self.viewport_width, "height": self.viewport_height}
        }
        if self.storage_state and self.storage_state.exists():
            context_options["storage_state"] = str(self.storage_state)
        self._context = self._browser.new_context(
            **context_options
        )
        self.page = self._context.new_page()

    def close(self) -> None:
        """关闭浏览器；如果指定了路径，就保存最新 cookies/localStorage。"""
        self.save_state()
        if self._context is not None:
            self._context.close()
            self._context = None
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None

    def save_state(self) -> None:
        """保存最新 cookies/localStorage，但不关闭浏览器。"""
        if self._context is not None:
            if self.save_storage_state:
                self.save_storage_state.parent.mkdir(parents=True, exist_ok=True)
                self._context.storage_state(path=str(self.save_storage_state))

    def goto(self, url: str) -> str:
        """打开目标页面，并等待初始 DOM 可用。"""
        page = self._require_page()
        page.goto(url, wait_until="domcontentloaded")
        self._settle()
        return f"已跳转到 {page.url}"

    def execute(self, tool: str, args: dict[str, Any]) -> str:
        """执行模型选择的单个工具动作。"""
        page = self._require_page()
        if tool == "goto":
            return self.goto(str(args["url"]))
        if tool == "click_element":
            return self.click_element(str(args["id"]))
        if tool == "fill_element":
            return self.fill_element(str(args["id"]), str(args["text"]))
        if tool == "open_field_by_label":
            return self.open_field_by_label(str(args["label"]))
        if tool == "fill_field_by_label":
            return self.fill_field_by_label(str(args["label"]), str(args["text"]))
        if tool == "choose_radio_by_label":
            return self.choose_radio_by_label(str(args["label"]), str(args["option"]))
        if tool == "select_option_by_text":
            exact = bool(args.get("exact", True))
            return self.select_option_by_text(str(args["text"]), exact=exact)
        if tool == "inspect_artifacts":
            return self.inspect_artifacts()
        if tool == "open_model_compare":
            return self.open_model_compare()
        if tool == "record_visual_comparison":
            return self.record_visual_comparison(args)
        if tool == "close_overlay":
            return self.close_overlay()
        if tool == "click":
            page.locator(str(args["selector"])).first.click(timeout=8000)
            self._settle()
            return f"已点击 selector {args['selector']!r}"
        if tool == "click_text":
            exact = bool(args.get("exact", False))
            try:
                page.get_by_text(str(args["text"]), exact=exact).first.click(timeout=8000)
                self._settle()
                return f"已点击文本 {args['text']!r}"
            except Exception as exc:
                return self._click_text_fallback(str(args["text"]), exact=exact, original_error=exc)
        if tool == "fill":
            page.locator(str(args["selector"])).first.fill(str(args["text"]), timeout=8000)
            self._settle()
            return f"已填写 selector {args['selector']!r}"
        if tool == "press":
            selector = args.get("selector")
            if selector:
                page.locator(str(selector)).first.focus(timeout=8000)
            page.keyboard.press(str(args["key"]))
            self._settle()
            return f"已按下按键 {args['key']!r}"
        if tool == "scroll":
            pixels = int(args.get("pixels", 600))
            page.mouse.wheel(0, pixels)
            self._settle()
            return f"已滚动 {pixels} 像素"
        if tool == "wait":
            seconds = float(args.get("seconds", 1))
            time.sleep(max(0, min(seconds, 10)))
            self._settle()
            return f"已等待 {seconds:g} 秒"
        if tool == "screenshot":
            return "已截取新的页面观察"

        raise ValueError(f"未知工具: {tool}")

    def submit_current_task(self) -> str:
        """由前端人工确认后，提交当前题并尽量进入下一题。"""
        page = self._require_page()
        result = page.evaluate(_SUBMIT_CURRENT_TASK_SCRIPT, {"phase": "submit"})
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "未找到可点击的提交按钮"))
        page.mouse.click(float(result["x"]), float(result["y"]))
        self._settle()
        clicked = [f"提交: {result.get('summary', '')}"]

        # 有些平台提交后还会出现确认弹窗或“继续下一题”按钮；只处理这些后续动作，不再点击新的提交按钮。
        for _ in range(2):
            time.sleep(0.8)
            follow_up = page.evaluate(_SUBMIT_CURRENT_TASK_SCRIPT, {"phase": "after_submit"})
            if not follow_up.get("ok"):
                continue
            page.mouse.click(float(follow_up["x"]), float(follow_up["y"]))
            self._settle()
            clicked.append(f"后续: {follow_up.get('summary', '')}")
            break
        return "；".join(clicked)

    def click_element(self, element_id: str) -> str:
        """点击上一轮 observation 中注册过的元素 ID。"""
        element = self._get_registered_element(element_id)
        self._click_registered_element(element)
        self._settle()
        return f"已点击元素 {element_id}: {element.get('summary', '')}"

    def fill_element(self, element_id: str, text: str) -> str:
        """填写上一轮 observation 中注册过的输入元素 ID。"""
        element = self._get_registered_element(element_id)
        locator = self._locator_for_registered_element(element)
        locator.scroll_into_view_if_needed(timeout=5000)
        try:
            locator.fill(text, timeout=8000)
        except Exception:
            locator.click(timeout=5000)
            page = self._require_page()
            page.keyboard.press("Control+A")
            page.keyboard.type(text)
        self._settle()
        return f"已填写元素 {element_id}: {element.get('summary', '')}"

    def open_field_by_label(self, label: str) -> str:
        """点击与 label 关联的通用表单控件，常用于打开下拉框。"""
        page = self._require_page()
        result = page.evaluate(_OPEN_FIELD_BY_LABEL_SCRIPT, {"label": label})
        if not result.get("ok"):
            raise RuntimeError(result.get("error", f"未找到字段: {label}"))
        page.mouse.click(float(result["x"]), float(result["y"]))
        self._settle()
        return f"已打开字段 {label}: {result.get('summary', '')}"

    def fill_field_by_label(self, label: str, text: str) -> str:
        """填写与 label 关联的 input/textarea/contenteditable。"""
        page = self._require_page()
        result = page.evaluate(_FILL_FIELD_BY_LABEL_SCRIPT, {"label": label, "text": text})
        if not result.get("ok"):
            raise RuntimeError(result.get("error", f"未找到可填写字段: {label}"))
        self._settle()
        return f"已填写字段 {label}: {result.get('summary', '')}"

    def choose_radio_by_label(self, label: str, option: str) -> str:
        """在某个 label 对应的问题组里选择单选/分段控件选项。"""
        page = self._require_page()
        result = page.evaluate(_CHOOSE_OPTION_BY_LABEL_SCRIPT, {"label": label, "option": option})
        if not result.get("ok"):
            raise RuntimeError(result.get("error", f"未找到选项: {label} -> {option}"))
        self._settle()
        return f"已选择 {label}: {option}"

    def select_option_by_text(self, text: str, *, exact: bool = True) -> str:
        """点击当前已展开下拉菜单中的可见选项文本。"""
        page = self._require_page()
        result = page.evaluate(_CLICK_VISIBLE_TEXT_SCRIPT, {"text": text, "exact": exact})
        if not result.get("ok"):
            if exact:
                page.get_by_text(text, exact=True).last.click(timeout=8000)
            else:
                page.get_by_text(text, exact=False).last.click(timeout=8000)
        else:
            page.mouse.click(float(result["x"]), float(result["y"]))
        self._settle()
        return f"已点击选项文本 {text!r}"

    def inspect_artifacts(self) -> str:
        """打开当前页面最合适的产物/证据入口，例如预览、链接、对比、视频或详情。"""
        page = self._require_page()
        result = page.evaluate(_INSPECT_ARTIFACTS_SCRIPT)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "未找到可检查的产物/证据入口"))
        page.mouse.click(float(result["x"]), float(result["y"]))
        self._settle()
        return f"已打开/检查证据入口: {result.get('summary', '')}"

    def open_model_compare(self) -> str:
        """打开 A/B 产物的并排放大对比视图，避免只看缩略图就下判断。"""
        page = self._require_page()
        result = page.evaluate(_INSPECT_ARTIFACTS_SCRIPT)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "未找到并排放大对比按钮"))
        page.mouse.click(float(result["x"]), float(result["y"]))
        self._settle()
        return f"已打开模型产物并排放大对比: {result.get('summary', '')}"

    def record_visual_comparison(self, args: dict[str, Any]) -> str:
        """记录模型在放大证据视图中完成的四维度逐项比较。"""
        fields = [
            ("页面用途", args.get("page_purpose")),
            ("布局与信息层级", args.get("layout")),
            ("色彩与排版", args.get("color_typography")),
            ("图像、图标与素材质量", args.get("image_material")),
            ("一致性与细节精致度", args.get("consistency_detail")),
            ("结论检查", args.get("same_decision_check")),
        ]
        summary = "；".join(
            f"{name}: {str(value).strip()}"
            for name, value in fields
            if str(value or "").strip()
        )
        return f"已记录逐项视觉比较: {summary}"

    def close_overlay(self) -> str:
        """关闭当前弹层/放大预览，回到标注表单。"""
        page = self._require_page()
        result = page.evaluate(_CLOSE_OVERLAY_SCRIPT)
        if result.get("ok"):
            page.mouse.click(float(result["x"]), float(result["y"]))
        else:
            page.keyboard.press("Escape")
        self._settle()
        return "已尝试关闭当前弹层/预览"

    def _click_text_fallback(self, text: str, *, exact: bool, original_error: Exception) -> str:
        """文本节点本身不可点时，改点最近的真实交互控件。"""
        page = self._require_page()
        result = page.evaluate(_CLICK_TEXT_FALLBACK_SCRIPT, {"text": text, "exact": exact})
        if not result.get("ok"):
            raise original_error
        page.mouse.click(float(result["x"]), float(result["y"]))
        self._settle()
        return f"已通过文本兜底点击 {text!r}: {result.get('summary', '')}"

    def login_required(self) -> bool:
        """基于页面 URL、正文和可见登录控件判断当前是否需要人工登录。"""
        page = self._require_page()
        self._settle()
        result = self._safe(lambda: page.evaluate(_LOGIN_REQUIRED_SCRIPT), {})
        return bool(result.get("loginRequired"))

    def wait_for_manual_login(
        self,
        *,
        timeout_seconds: float = 600,
        check_interval_seconds: float = 2,
    ) -> str:
        """如果当前是登录/授权页，就等待用户在浏览器里手动登录完成。"""
        if not self.login_required():
            return "当前页面未检测到登录/授权要求。"

        if not self.headed:
            raise RuntimeError("检测到需要登录/授权，但当前是无头浏览器；请加 --headed 或启用默认登录等待。")

        page = self._require_page()
        deadline = time.monotonic() + timeout_seconds
        print("检测到登录/授权页面，请在打开的浏览器窗口中完成登录。")
        print(f"登录完成后我会自动继续，最长等待 {timeout_seconds:g} 秒。")

        while time.monotonic() < deadline:
            self._settle()
            if not self.login_required():
                self._settle()
                return f"检测到登录完成，当前页面: {page.url}"
            time.sleep(max(0.5, check_interval_seconds))

        raise TimeoutError(f"等待人工登录超时，已等待 {timeout_seconds:g} 秒。")

    def observe(self, step: int) -> BrowserObservation:
        """截图并抽取页面文字/可交互元素，作为下一轮 ReAct 的观察。"""
        page = self._require_page()
        self._settle()
        screenshot_path = self.screenshot_dir / f"step-{step:02d}.png"
        page.screenshot(path=str(screenshot_path), full_page=False)
        title = self._safe(lambda: page.title(), "")
        text = self._safe(lambda: page.locator("body").inner_text(timeout=2000), "")
        snapshot = self._safe(lambda: page.evaluate(_PAGE_OBSERVATION_SCRIPT), {})
        elements = snapshot.get("elements", []) if isinstance(snapshot, dict) else []
        form_fields = snapshot.get("formFields", []) if isinstance(snapshot, dict) else []
        self._element_registry = {
            str(element.get("id")): element
            for element in elements
            if element.get("id")
        }
        return BrowserObservation(
            url=page.url,
            title=title,
            screenshot_path=screenshot_path.resolve(),
            text_excerpt=_compact_text(text, limit=3500),
            elements=elements,
            form_fields=form_fields,
        )

    def _settle(self) -> None:
        """尽量等页面稳定；动态页面超时也不阻塞整个 agent。"""
        page = self._require_page()
        try:
            page.wait_for_load_state("networkidle", timeout=3000)
        except PlaywrightTimeoutError:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=1000)
            except PlaywrightTimeoutError:
                pass

    def _require_page(self) -> Page:
        if self.page is None:
            raise RuntimeError("浏览器会话尚未启动")
        return self.page

    @staticmethod
    def _safe(callable_obj: Any, default: Any) -> Any:
        """观察阶段不因单项信息抽取失败而中断整轮循环。"""
        try:
            return callable_obj()
        except Exception:
            return default

    def _get_registered_element(self, element_id: str) -> dict[str, Any]:
        element = self._element_registry.get(element_id)
        if not element:
            known = ", ".join(sorted(self._element_registry)[:20])
            raise KeyError(f"未知元素 id: {element_id}。当前可用 id: {known}")
        return element

    def _locator_for_registered_element(self, element: dict[str, Any]) -> Any:
        page = self._require_page()
        element_id = str(element["id"])
        return page.locator(f'[data-agent-id="{element_id}"]').first

    def _click_registered_element(self, element: dict[str, Any]) -> None:
        locator = self._locator_for_registered_element(element)
        try:
            locator.scroll_into_view_if_needed(timeout=5000)
            locator.click(timeout=8000)
            return
        except Exception:
            bbox = element.get("bbox") or {}
            x = float(bbox.get("x", 0)) + float(bbox.get("width", 0)) / 2
            y = float(bbox.get("y", 0)) + float(bbox.get("height", 0)) / 2
            if x <= 0 or y <= 0:
                raise
            self._require_page().mouse.click(x, y)


class ThreadedBrowserSession:
    """把同步 Playwright 会话隔离到独立线程，避免 FastAPI asyncio 事件循环冲突。"""

    def __init__(
        self,
        *,
        browser_name: str = "chromium",
        headed: bool = False,
        slow_mo: int = 0,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        screenshot_dir: str | Path = "output/playwright",
        storage_state: str | Path | None = None,
        save_storage_state: str | Path | None = None,
        keep_open: bool = False,
        pause_on_keep_open: bool = True,
    ) -> None:
        self.keep_open = keep_open
        self.pause_on_keep_open = pause_on_keep_open
        self.page = None
        self._kwargs = {
            "browser_name": browser_name,
            "headed": headed,
            "slow_mo": slow_mo,
            "viewport_width": viewport_width,
            "viewport_height": viewport_height,
            "screenshot_dir": screenshot_dir,
            "storage_state": storage_state,
            "save_storage_state": save_storage_state,
            "keep_open": False,
            "pause_on_keep_open": False,
        }
        self._commands: queue.Queue[Any] = queue.Queue()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._startup_error: BaseException | None = None
        self._open = False
        self._last_url = ""

    def __enter__(self) -> "ThreadedBrowserSession":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.keep_open and exc_type is None:
            self.save_state()
            if not self.pause_on_keep_open:
                return
            print("浏览器已保留在当前页面。按 Enter 后关闭浏览器并结束程序。")
            try:
                input()
            except EOFError:
                pass
        self.close()

    @property
    def is_open(self) -> bool:
        """后端通过代理状态判断保留的浏览器线程是否仍可继续操作。"""
        return self._open and self._thread is not None and self._thread.is_alive()

    @property
    def current_url(self) -> str:
        """返回浏览器线程最近一次观察到的 URL。"""
        return self._last_url

    def start(self) -> None:
        """启动专用浏览器线程，并等待 Playwright 初始化完成。"""
        if self.is_open:
            return
        self._ready.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._worker_main,
            name="annotation-playwright",
            daemon=False,
        )
        self._thread.start()
        if not self._ready.wait(timeout=60):
            raise RuntimeError("浏览器线程启动超时。")
        if self._startup_error is not None:
            raise RuntimeError(f"浏览器线程启动失败: {self._startup_error}") from self._startup_error

    def close(self) -> None:
        """关闭专用浏览器线程中的 Playwright 会话。"""
        if self._thread is None:
            self._open = False
            return
        if self._thread.is_alive():
            try:
                self._call("__close__")
            finally:
                self._thread.join(timeout=10)
        self._open = False

    def save_state(self) -> None:
        """在线程内保存最新登录态。"""
        if self.is_open:
            self._call("save_state")

    def goto(self, url: str) -> str:
        """在线程内打开目标页面。"""
        return str(self._call("goto", url))

    def execute(self, tool: str, args: dict[str, Any]) -> str:
        """在线程内执行 agent 选择的浏览器工具。"""
        return str(self._call("execute", tool, args))

    def submit_current_task(self) -> str:
        """在线程内提交当前题并进入后续状态。"""
        return str(self._call("submit_current_task"))

    def login_required(self) -> bool:
        """在线程内判断当前页面是否需要人工登录。"""
        return bool(self._call("login_required"))

    def wait_for_manual_login(
        self,
        *,
        timeout_seconds: float = 600,
        check_interval_seconds: float = 2,
    ) -> str:
        """在线程内等待人工完成登录。"""
        return str(
            self._call(
                "wait_for_manual_login",
                timeout_seconds=timeout_seconds,
                check_interval_seconds=check_interval_seconds,
            )
        )

    def observe(self, step: int) -> BrowserObservation:
        """在线程内截图并抽取页面状态。"""
        observation = self._call("observe", step)
        if isinstance(observation, BrowserObservation):
            self._last_url = observation.url
        return observation

    def _worker_main(self) -> None:
        session: BrowserSession | None = None
        try:
            session = BrowserSession(**self._kwargs)
            session.start()
            self._last_url = session.current_url
            self._open = True
            self._ready.set()

            while True:
                method, args, kwargs, future = self._commands.get()
                try:
                    if method == "__close__":
                        session.close()
                        self._open = False
                        future.set_result(None)
                        break
                    result = getattr(session, method)(*args, **kwargs)
                    self._last_url = session.current_url
                    future.set_result(result)
                except BaseException as exc:
                    future.set_exception(exc)
        except BaseException as exc:
            self._startup_error = exc
            self._open = False
            self._ready.set()
        finally:
            self._open = False

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._thread is None or not self._thread.is_alive():
            if self._startup_error is not None:
                raise RuntimeError(f"浏览器线程不可用: {self._startup_error}") from self._startup_error
            raise RuntimeError("浏览器线程尚未启动或已经关闭。")
        future: Future[Any] = Future()
        self._commands.put((method, args, kwargs, future))
        return future.result()


def _compact_text(text: str, *, limit: int) -> str:
    """压缩页面正文，避免把过长文本全部塞进模型上下文。"""
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[:limit] + " ..."


_PAGE_OBSERVATION_SCRIPT = r"""
() => {
  // 在页面内抽取常见可交互元素，并给每个元素写入稳定的 data-agent-id。
  const selectors = [
    'button',
    'a',
    'input',
    'textarea',
    'select',
    '[role="button"]',
    '[role="link"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="combobox"]',
    '[role="textbox"]',
    '[contenteditable="true"]',
    '[aria-label]',
    '[aria-expanded]',
    '.ant-select-selector',
    '.semi-select-selection',
    '.arco-select-view',
    '.arco-select',
    '.ant-btn',
    '.ant-input',
    '.ant-radio-button-wrapper',
    '.ant-segmented-item',
    '.semi-radio',
    '.ant-radio-wrapper',
    'label'
  ];

  function isVisible(el) {
    // 只保留当前视口内可见的元素，减少模型点到隐藏控件的概率。
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 &&
      rect.height > 0 &&
      style.visibility !== 'hidden' &&
      style.display !== 'none' &&
      rect.bottom >= 0 &&
      rect.right >= 0 &&
      rect.top <= window.innerHeight &&
      rect.left <= window.innerWidth;
  }

  function clean(value) {
    // 元素文字只保留短摘要，防止单个控件占满 observation。
    return (value || '').replace(/\s+/g, ' ').trim();
  }

  function short(value, limit = 140) {
    const text = clean(value);
    return text.length > limit ? text.slice(0, limit) + ' ...' : text;
  }

  function cssEscape(value) {
    // 优先用浏览器原生 CSS.escape；旧环境下退化成简单转义。
    if (window.CSS && window.CSS.escape) {
      return window.CSS.escape(value);
    }
    return String(value).replace(/["\\]/g, '\\$&');
  }

  function stableSelectorFor(el) {
    const agentId = el.getAttribute('data-agent-id');
    if (agentId) return `[data-agent-id="${cssEscape(agentId)}"]`;

    // selector 优先级：id / test id / aria-label / name / 结构路径。
    if (el.id) return '#' + cssEscape(el.id);
    const testId = el.getAttribute('data-testid') || el.getAttribute('data-test-id');
    if (testId) return '[data-testid="' + cssEscape(testId) + '"]';
    if (el.getAttribute('aria-label')) {
      return el.tagName.toLowerCase() + '[aria-label="' + cssEscape(el.getAttribute('aria-label')) + '"]';
    }
    if (el.getAttribute('name')) {
      return el.tagName.toLowerCase() + '[name="' + cssEscape(el.getAttribute('name')) + '"]';
    }

    const parts = [];
    let current = el;
    while (current && current.nodeType === Node.ELEMENT_NODE && parts.length < 5) {
      const tag = current.tagName.toLowerCase();
      const parent = current.parentElement;
      if (!parent) {
        parts.unshift(tag);
        break;
      }
      const sameTag = Array.from(parent.children).filter(child => child.tagName === current.tagName);
      const index = sameTag.indexOf(current) + 1;
      parts.unshift(sameTag.length > 1 ? `${tag}:nth-of-type(${index})` : tag);
      current = parent;
    }
    return parts.join(' > ');
  }

  function directText(el) {
    const clone = el.cloneNode(true);
    clone.querySelectorAll('script, style, svg, img, input, textarea, select, button, a').forEach((node) => node.remove());
    return clean(clone.innerText || clone.textContent || '');
  }

  function nearestTextBefore(el) {
    let current = el;
    for (let depth = 0; current && depth < 5; depth += 1) {
      let sibling = current.previousElementSibling;
      while (sibling) {
        const text = clean(sibling.innerText || sibling.textContent || '');
        if (text && text.length <= 160) return text;
        sibling = sibling.previousElementSibling;
      }
      current = current.parentElement;
    }
    return '';
  }

  function labelFor(el) {
    const aria = clean(el.getAttribute('aria-label') || el.getAttribute('title'));
    if (aria) return aria;
    if (el.id) {
      const linked = document.querySelector(`label[for="${cssEscape(el.id)}"]`);
      const text = linked ? clean(linked.innerText || linked.textContent || '') : '';
      if (text) return text;
    }
    const closestLabel = el.closest('label');
    if (closestLabel) {
      const text = clean(closestLabel.innerText || closestLabel.textContent || '');
      if (text) return text;
    }
    const placeholder = clean(el.getAttribute('placeholder'));
    const before = nearestTextBefore(el);
    if (before) return before;
    if (placeholder) return placeholder;

    let current = el.parentElement;
    for (let depth = 0; current && depth < 4; depth += 1) {
      const own = directText(current);
      if (own && own.length <= 120) return own;
      current = current.parentElement;
    }
    return '';
  }

  function controlType(el) {
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const className = String(el.className || '').toLowerCase();
    if (tag === 'textarea') return 'textarea';
    if (tag === 'select' || role === 'combobox' || className.includes('select')) return 'dropdown';
    if (type === 'radio' || role === 'radio' || className.includes('radio')) return 'radio';
    if (type === 'checkbox' || role === 'checkbox') return 'checkbox';
    if (tag === 'input' || role === 'textbox' || el.isContentEditable) return 'text';
    if (tag === 'button' || role === 'button') return 'button';
    if (tag === 'a' || role === 'link') return 'link';
    return role || tag;
  }

  function valueFor(el) {
    if ('value' in el && el.value) return clean(el.value);
    const selected = el.getAttribute('aria-selected');
    const checked = el.getAttribute('aria-checked');
    if (selected) return `aria-selected=${selected}`;
    if (checked) return `aria-checked=${checked}`;
    return '';
  }

  const seen = new Set();
  const candidates = Array.from(document.querySelectorAll(selectors.join(',')))
    .filter((el) => {
      if (seen.has(el)) return false;
      seen.add(el);
      return true;
    });

  const elements = candidates
    .filter(isVisible)
    .slice(0, 80)
    .map((el, index) => {
      const id = `e${index}`;
      el.setAttribute('data-agent-id', id);
      const rect = el.getBoundingClientRect();
      const text = short(el.innerText || el.value || el.getAttribute('placeholder') || el.textContent);
      const label = short(labelFor(el));
      const type = controlType(el);
      return {
        id,
        tag: el.tagName.toLowerCase(),
        role: el.getAttribute('role') || '',
        controlType: type,
        inputType: el.getAttribute('type') || '',
        text,
        label,
        value: short(valueFor(el), 100),
        placeholder: short(el.getAttribute('placeholder') || ''),
        aria: short(el.getAttribute('aria-label') || el.getAttribute('title')),
        disabled: Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true'),
        checked: Boolean(el.checked || el.getAttribute('aria-checked') === 'true'),
        summary: short([label, text, valueFor(el)].filter(Boolean).join(' | '), 180),
        selector: stableSelectorFor(el),
        bbox: {
          x: Math.round(rect.x),
          y: Math.round(rect.y),
          width: Math.round(rect.width),
          height: Math.round(rect.height)
        }
      };
    });

  const formFields = elements
    .filter((item) => ['text', 'textarea', 'dropdown', 'radio', 'checkbox'].includes(item.controlType))
    .map((item) => ({
      id: item.id,
      label: item.label || item.placeholder || item.text,
      type: item.controlType,
      text: item.text,
      value: item.value,
      placeholder: item.placeholder,
      checked: item.checked,
      bbox: item.bbox
    }))
    .filter((item) => item.label || item.text || item.placeholder);

  return { elements, formFields };
}
"""


_CLICK_VISIBLE_TEXT_SCRIPT = r"""
(args) => {
  const target = normalize(args.text || '');
  const exact = Boolean(args.exact);

  function normalize(value) {
    return String(value || '').replace(/\s+/g, '').toLowerCase();
  }

  function clean(value) {
    return String(value || '').replace(/\s+/g, ' ').trim();
  }

  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 &&
      rect.height > 0 &&
      style.visibility !== 'hidden' &&
      style.display !== 'none' &&
      rect.bottom >= 0 &&
      rect.right >= 0 &&
      rect.top <= window.innerHeight &&
      rect.left <= window.innerWidth;
  }

  function matches(value) {
    const normalized = normalize(value);
    return exact ? normalized === target : normalized.includes(target);
  }

  function bestClickableFor(el) {
    const preferred = el.closest([
      '.ant-select-item-option',
      '.semi-select-option',
      '.arco-select-option',
      'button',
      'a',
      '[role="option"]',
      '[role="button"]',
      'label'
    ].join(','));
    if (preferred && visible(preferred)) return preferred;
    return el;
  }

  const candidates = Array.from(document.querySelectorAll('body *'))
    .filter(visible)
    .map((el) => {
      const rect = el.getBoundingClientRect();
      const text = clean(el.innerText || el.textContent || el.getAttribute('aria-label') || el.getAttribute('title') || '');
      return {
        el,
        text,
        area: rect.width * rect.height,
        distance: Math.abs(normalize(text).length - target.length)
      };
    })
    .filter((item) => item.text && matches(item.text))
    .sort((left, right) => left.distance - right.distance || left.area - right.area);

  if (!candidates.length) return { ok: false, error: `未找到可见文本: ${args.text}` };
  const targetEl = bestClickableFor(candidates[0].el);
  targetEl.scrollIntoView({ block: 'center', inline: 'center' });
  const rect = targetEl.getBoundingClientRect();
  return {
    ok: true,
    x: rect.left + rect.width / 2,
    y: rect.top + rect.height / 2,
    summary: candidates[0].text
  };
}
"""


_INSPECT_ARTIFACTS_SCRIPT = r"""
() => {
  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 &&
      rect.height > 0 &&
      style.visibility !== 'hidden' &&
      style.display !== 'none' &&
      rect.bottom >= 0 &&
      rect.right >= 0 &&
      rect.top <= window.innerHeight &&
      rect.left <= window.innerWidth;
  }

  function clean(value) {
    return String(value || '').replace(/\s+/g, ' ').trim();
  }

  const keywordGroups = [
    ['并排放大对比', '放大对比', '对比', 'compare'],
    ['预览', 'preview', '查看结果', '运行结果', '查看页面', '打开页面', '详情', '查看详情', '查看产物', '产物'],
    ['网站链接', '网页链接', '链接', '打开链接', 'open'],
    ['播放', '视频', 'play', '查看视频'],
    ['图片', '截图', '查看图片', '附件']
  ];
  const blockedWords = ['提交', '继续下一题', '暂存', '重置', '复制题号', '收起', '未阅读', '我已阅读'];

  function rank(text) {
    const lower = text.toLowerCase();
    if (blockedWords.some((word) => lower.includes(word.toLowerCase()))) return -1;
    for (let groupIndex = 0; groupIndex < keywordGroups.length; groupIndex += 1) {
      if (keywordGroups[groupIndex].some((word) => lower.includes(word.toLowerCase()))) {
        return groupIndex;
      }
    }
    return -1;
  }

  function bestClickableFor(el) {
    const preferred = el.closest([
      'button',
      'a',
      '[role="button"]',
      '.ant-btn',
      '.semi-button',
      '.arco-btn',
      'label'
    ].join(','));
    if (preferred && visible(preferred)) return preferred;
    let current = el;
    for (let depth = 0; current && depth < 5; depth += 1) {
      const nested = current.querySelector('button, a, [role="button"], .ant-btn, .semi-button, .arco-btn');
      if (nested && visible(nested)) return nested;
      current = current.parentElement;
    }
    return el;
  }

  const candidates = Array.from(document.querySelectorAll('button, [role="button"], a, .ant-btn, .semi-button, .arco-btn, body *'))
    .filter(visible)
    .map((el) => {
      const text = clean(el.innerText || el.textContent || el.getAttribute('aria-label') || el.getAttribute('title') || '');
      const rect = el.getBoundingClientRect();
      return { el: bestClickableFor(el), text, rank: rank(text), area: rect.width * rect.height };
    })
    .filter((item) => item.rank >= 0)
    .sort((left, right) => {
      if (left.rank !== right.rank) return left.rank - right.rank;
      const topDiff = left.el.getBoundingClientRect().top - right.el.getBoundingClientRect().top;
      if (topDiff !== 0) return topDiff;
      return left.area - right.area;
    });

  if (!candidates.length) {
    return { ok: false, error: '未找到可见的产物/证据入口按钮' };
  }

  const target = candidates[0].el;
  target.scrollIntoView({ block: 'center', inline: 'center' });
  const rect = target.getBoundingClientRect();
  return {
    ok: true,
    x: rect.left + rect.width / 2,
    y: rect.top + rect.height / 2,
    summary: candidates[0].text
  };
}
"""


_CLOSE_OVERLAY_SCRIPT = r"""
() => {
  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  }

  const selectors = [
    '[aria-label="Close"]',
    '[aria-label="close"]',
    '[aria-label="关闭"]',
    '.ant-modal-close',
    '.semi-modal-close',
    '.arco-modal-close',
    'button'
  ];
  const buttons = Array.from(document.querySelectorAll(selectors.join(','))).filter(visible);
  const target = buttons.find((el) => {
    const text = String(el.innerText || el.textContent || el.getAttribute('aria-label') || '').trim().toLowerCase();
    return ['关闭', 'close', '×', 'x'].some((keyword) => text.includes(keyword));
  });
  if (!target) return { ok: false };
  target.scrollIntoView({ block: 'center', inline: 'center' });
  const rect = target.getBoundingClientRect();
  return { ok: true, x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}
"""


_SUBMIT_CURRENT_TASK_SCRIPT = r"""
(args) => {
  const phase = args.phase || 'submit';

  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    const disabled = el.disabled ||
      el.getAttribute('aria-disabled') === 'true' ||
      el.classList.contains('disabled') ||
      el.classList.contains('ant-btn-disabled');
    return !disabled &&
      rect.width > 0 &&
      rect.height > 0 &&
      style.visibility !== 'hidden' &&
      style.display !== 'none' &&
      rect.bottom >= 0 &&
      rect.right >= 0 &&
      rect.top <= window.innerHeight &&
      rect.left <= window.innerWidth;
  }

  function clean(value) {
    return String(value || '').replace(/\s+/g, ' ').trim();
  }

  function score(text) {
    const normalized = text.replace(/\s+/g, '').toLowerCase();
    if (!normalized) return -1;
    if (['暂存', '保存', '重置', '复制题号', '收起', '未阅读', '我已阅读', '阅读prompt'].some((word) => normalized.includes(word.toLowerCase()))) {
      return -1;
    }
    if (phase === 'submit') {
      if (normalized === '提交') return 120;
      if (normalized.includes('提交') && !normalized.includes('暂存')) return 110;
      if (normalized.includes('确认提交')) return 100;
      if (normalized === '确定' || normalized === '确认') return 80;
      if (normalized.includes('继续下一题') || normalized === '下一题') return 60;
      return -1;
    }
    if (normalized.includes('继续下一题')) return 120;
    if (normalized === '下一题') return 110;
    if (normalized.includes('确认提交')) return 100;
    if (normalized === '确定' || normalized === '确认') return 90;
    if (normalized.includes('已提交') || normalized.includes('成功')) return -1;
    return -1;
  }

  function bestClickableFor(el) {
    const preferred = el.closest([
      'button',
      '[role="button"]',
      'input[type="button"]',
      'input[type="submit"]',
      '.ant-btn',
      '.semi-button',
      '.arco-btn'
    ].join(','));
    return preferred && visible(preferred) ? preferred : el;
  }

  const candidates = Array.from(document.querySelectorAll([
    'button',
    '[role="button"]',
    'input[type="button"]',
    'input[type="submit"]',
    '.ant-btn',
    '.semi-button',
    '.arco-btn'
  ].join(',')))
    .filter(visible)
    .map((el) => {
      const target = bestClickableFor(el);
      const rect = target.getBoundingClientRect();
      const text = clean(el.innerText || el.textContent || el.value || el.getAttribute('aria-label') || el.getAttribute('title') || '');
      return {
        el: target,
        text,
        score: score(text),
        top: rect.top,
        right: window.innerWidth - rect.right
      };
    })
    .filter((item) => item.score > 0)
    .sort((left, right) => right.score - left.score || left.top - right.top || left.right - right.right);

  if (!candidates.length) {
    return { ok: false, error: phase === 'submit' ? '未找到可见提交按钮' : '未找到提交后的确认或下一题按钮' };
  }

  const target = candidates[0].el;
  target.scrollIntoView({ block: 'center', inline: 'center' });
  const rect = target.getBoundingClientRect();
  return {
    ok: true,
    x: rect.left + rect.width / 2,
    y: rect.top + rect.height / 2,
    summary: candidates[0].text
  };
}
"""


_CLICK_TEXT_FALLBACK_SCRIPT = r"""
(args) => {
  const targetText = normalize(args.text || '');
  const exact = Boolean(args.exact);

  function normalize(value) {
    return String(value || '').replace(/\s+/g, '').toLowerCase();
  }

  function clean(value) {
    return String(value || '').replace(/\s+/g, ' ').trim();
  }

  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  }

  function matches(text) {
    const value = normalize(text);
    if (!value) return false;
    return exact ? value === targetText : value.includes(targetText);
  }

  function bestClickableFor(textEl) {
    const preferred = textEl.closest([
      '.ant-select-selector',
      '.semi-select-selection',
      '.arco-select-view',
      '.arco-select',
      '[role="combobox"]',
      '[role="button"]',
      'button',
      'a',
      'label'
    ].join(','));
    if (preferred && visible(preferred)) return preferred;

    let current = textEl.parentElement;
    for (let depth = 0; current && depth < 5; depth += 1) {
      const nested = current.querySelector([
        'input[role="combobox"]',
        '.ant-select-selector',
        '.semi-select-selection',
        '.arco-select-view',
        '.arco-select',
        '[role="button"]',
        'button',
        'a',
        'label'
      ].join(','));
      if (nested && visible(nested)) return nested;
      current = current.parentElement;
    }
    return textEl;
  }

  const textElements = Array.from(document.querySelectorAll('body *'))
    .filter(visible)
    .map((el) => {
      const rect = el.getBoundingClientRect();
      const text = el.innerText || el.textContent || el.getAttribute('placeholder') || '';
      return {
        el,
        text,
        distance: Math.abs(normalize(text).length - targetText.length),
        area: rect.width * rect.height
      };
    })
    .filter((item) => matches(item.text))
    .sort((a, b) => a.distance - b.distance || a.area - b.area)
    .map((item) => item.el);

  if (!textElements.length) {
    return { ok: false, error: `未找到文本: ${args.text}` };
  }

  let clickable = bestClickableFor(textElements[0]);
  const selectRoot = clickable.closest('.ant-select, .semi-select, .arco-select');
  if (selectRoot) {
    const selectTarget = selectRoot.querySelector('input[role="combobox"], .ant-select-selector, .semi-select-selection, .arco-select-view');
    if (selectTarget && visible(selectTarget)) clickable = selectTarget;
  }

  clickable.scrollIntoView({ block: 'center', inline: 'center' });
  const rect = clickable.getBoundingClientRect();
  return {
    ok: true,
    x: rect.left + rect.width / 2,
    y: rect.top + rect.height / 2,
    summary: clean(clickable.innerText || clickable.value || clickable.getAttribute('placeholder') || clickable.getAttribute('aria-label') || clickable.tagName)
  };
}
"""


_OPEN_FIELD_BY_LABEL_SCRIPT = r"""
(args) => {
  const targetLabel = normalize(args.label || '');

  function normalize(value) {
    return String(value || '').replace(/\s+/g, '').toLowerCase();
  }

  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  }

  function clean(value) {
    return String(value || '').replace(/\s+/g, ' ').trim();
  }

  function labelVariants() {
    const raw = String(args.label || '');
    const withoutStep = raw.replace(/step\s*\d+(?:\.\d+)?/ig, '');
    const values = [raw, withoutStep];
    const normalizedRaw = normalize(raw);
    if (normalizedRaw.includes('页面用途') || normalizedRaw.includes('用途')) {
      values.push('页面用途', '用途');
    }
    return Array.from(new Set(values
      .map((item) => normalize(item))
      .filter(Boolean)));
  }

  function controlSummary(el) {
    return clean(el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.tagName);
  }

  function fieldSelector() {
    return [
      'input:not([type="hidden"])',
      'textarea',
      'select',
      'input[role="combobox"]',
      '[role="combobox"]',
      '[role="button"]',
      '[aria-expanded]',
      '.ant-select',
      '.ant-select-selector',
      '.semi-select-selection',
      '.arco-select-view',
      '.arco-select'
    ].join(',');
  }

  function bestClickTarget(el) {
    const root = el.closest('.ant-select, .semi-select, .arco-select');
    if (root) {
      const nested = root.querySelector('input[role="combobox"], .ant-select-selector, .semi-select-selection, .arco-select-view');
      if (nested && visible(nested)) return nested;
    }
    return el;
  }

  function score(el) {
    const variants = labelVariants();
    const own = normalize([
      el.getAttribute('aria-label'),
      el.getAttribute('placeholder'),
      el.getAttribute('title'),
      el.innerText,
      el.textContent
    ].filter(Boolean).join(' '));
    if (variants.some((item) => own.includes(item))) return 140;

    let current = el;
    for (let depth = 0; current && depth < 6; depth += 1) {
      const text = normalize(current.innerText || current.textContent || '');
      if (variants.some((item) => text.includes(item))) return 100 - depth;
      current = current.parentElement;
    }
    return 0;
  }

  function findFromLabelBlock() {
    const labels = Array.from(document.querySelectorAll('body *'))
      .filter(visible)
      .map((el) => {
        const rect = el.getBoundingClientRect();
        const text = el.innerText || el.textContent || '';
        return {
          el,
          text,
          distance: Math.abs(normalize(text).length - targetLabel.length),
          area: rect.width * rect.height
        };
      })
      .filter((item) => normalize(item.text).includes(targetLabel))
      .sort((a, b) => a.distance - b.distance || a.area - b.area)
      .map((item) => item.el);

    for (const labelEl of labels) {
      let current = labelEl;
      for (let depth = 0; current && depth < 7; depth += 1) {
        const controls = Array.from(current.querySelectorAll(fieldSelector()))
          .filter(visible)
          .filter((el) => el !== labelEl && !labelEl.contains(el));
        if (controls.length) return bestClickTarget(controls[0]);

        let sibling = current.nextElementSibling;
        while (sibling) {
          const siblingControls = Array.from(sibling.querySelectorAll(fieldSelector())).filter(visible);
          if (siblingControls.length) return bestClickTarget(siblingControls[0]);
          sibling = sibling.nextElementSibling;
        }
        current = current.parentElement;
      }
    }
    return null;
  }

  const candidates = Array.from(document.querySelectorAll(fieldSelector())).filter(visible);

  const ranked = candidates
    .map((el) => ({ el, score: score(el) }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score);

  const target = ranked.length ? bestClickTarget(ranked[0].el) : findFromLabelBlock();
  if (!target) {
    return { ok: false, error: `未找到 label 关联控件: ${args.label}` };
  }

  target.scrollIntoView({ block: 'center', inline: 'center' });
  const rect = target.getBoundingClientRect();
  return {
    ok: true,
    x: rect.left + rect.width / 2,
    y: rect.top + rect.height / 2,
    summary: controlSummary(target)
  };
}
"""


_FILL_FIELD_BY_LABEL_SCRIPT = r"""
(args) => {
  const targetLabel = normalize(args.label || '');
  const text = String(args.text || '');

  function normalize(value) {
    return String(value || '').replace(/\s+/g, '').toLowerCase();
  }

  function visible(el) {
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  }

  function score(el) {
    const aria = normalize(el.getAttribute('aria-label') || el.getAttribute('placeholder') || '');
    if (aria.includes(targetLabel)) return 120;
    let current = el;
    for (let depth = 0; current && depth < 6; depth += 1) {
      const content = normalize(current.innerText || current.textContent || '');
      if (content.includes(targetLabel)) return 100 - depth;
      current = current.parentElement;
    }
    return 0;
  }

  const candidates = Array.from(document.querySelectorAll('textarea, input, [contenteditable="true"], [role="textbox"]'))
    .filter(visible)
    .filter((el) => !['radio', 'checkbox', 'button', 'submit'].includes((el.getAttribute('type') || '').toLowerCase()));

  const ranked = candidates
    .map((el) => ({ el, score: score(el) }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score);

  if (!ranked.length) {
    return { ok: false, error: `未找到可填写字段: ${args.label}` };
  }

  const el = ranked[0].el;
  el.scrollIntoView({ block: 'center', inline: 'center' });
  el.focus();
  if (el.isContentEditable) {
    el.textContent = text;
  } else {
    el.value = text;
  }
  el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: text }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return { ok: true, summary: args.label };
}
"""


_CHOOSE_OPTION_BY_LABEL_SCRIPT = r"""
(args) => {
  const targetLabel = normalize(args.label || '');
  const targetOption = normalize(args.option || '');

  function normalize(value) {
    return String(value || '').replace(/\s+/g, '').toLowerCase();
  }

  function clean(value) {
    return String(value || '').replace(/\s+/g, ' ').trim();
  }

  function visible(el) {
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  }

  function hasLabelContext(el) {
    let current = el;
    for (let depth = 0; current && depth < 8; depth += 1) {
      const text = normalize(current.innerText || current.textContent || '');
      if (text.includes(targetLabel)) return true;
      current = current.parentElement;
    }
    return false;
  }

  const candidates = Array.from(document.querySelectorAll([
    'label',
    'button',
    '[role="radio"]',
    '[role="button"]',
    '[aria-checked]',
    '.ant-radio-wrapper',
    '.semi-radio',
    '.arco-radio'
  ].join(','))).filter(visible);

  const target = candidates.find((el) => {
    const text = normalize(el.innerText || el.value || el.getAttribute('aria-label') || el.textContent || '');
    return text.includes(targetOption) && hasLabelContext(el);
  }) || candidates.find((el) => {
    const text = normalize(el.innerText || el.value || el.getAttribute('aria-label') || el.textContent || '');
    return text.includes(targetOption);
  });

  if (!target) {
    return { ok: false, error: `未找到选项: ${args.label} -> ${args.option}` };
  }

  target.scrollIntoView({ block: 'center', inline: 'center' });
  target.click();
  const input = target.querySelector('input[type="radio"], input[type="checkbox"]');
  if (input) input.click();
  return { ok: true, summary: clean(target.innerText || target.textContent || '') };
}
"""


_LOGIN_REQUIRED_SCRIPT = r"""
() => {
  function visible(el) {
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    return rect.width > 0 &&
      rect.height > 0 &&
      style.visibility !== 'hidden' &&
      style.display !== 'none';
  }

  const url = location.href.toLowerCase();
  const title = (document.title || '').toLowerCase();
  const bodyText = (document.body?.innerText || '').replace(/\s+/g, ' ').toLowerCase();
  const visibleInputs = Array.from(document.querySelectorAll('input')).filter(visible);
  const visibleButtons = Array.from(document.querySelectorAll('button, [role="button"], input[type="submit"]')).filter(visible);

  const hasPasswordInput = visibleInputs.some((el) => {
    const type = (el.getAttribute('type') || '').toLowerCase();
    const name = (el.getAttribute('name') || '').toLowerCase();
    const placeholder = (el.getAttribute('placeholder') || '').toLowerCase();
    return type === 'password' || name.includes('password') || placeholder.includes('密码');
  });

  const hasLoginKeyword = [
    '登录',
    '登入',
    '登陆',
    '请登录',
    '未登录',
    '未授权',
    '无权限',
    '授权',
    '扫码登录',
    '验证码',
    'sign in',
    'log in',
    'login',
    'unauthorized',
    'access denied',
    'please sign in',
    'please log in'
  ].some((keyword) => bodyText.includes(keyword) || title.includes(keyword));

  const urlLooksLikeLogin = [
    '/login',
    '/signin',
    '/sign-in',
    '/auth',
    '/oauth',
    '/sso',
    '/cas',
    'login?',
    'signin?'
  ].some((keyword) => url.includes(keyword));

  const hasLoginButton = visibleButtons.some((el) => {
    const text = (el.innerText || el.value || el.getAttribute('aria-label') || '').toLowerCase();
    return ['登录', '登入', '授权', 'sign in', 'log in', 'login'].some((keyword) => text.includes(keyword));
  });

  return {
    loginRequired: hasPasswordInput ||
      (urlLooksLikeLogin && (hasLoginKeyword || hasLoginButton || visibleInputs.length > 0)) ||
      (hasLoginKeyword && hasLoginButton),
    url,
    title,
    hasPasswordInput,
    hasLoginKeyword,
    urlLooksLikeLogin,
    hasLoginButton
  };
}
"""
