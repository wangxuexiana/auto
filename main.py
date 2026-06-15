from __future__ import annotations

import argparse
import base64
from pathlib import Path
import struct
import zlib

from browse_agent import AgentConfig, ReActBrowserAgent
from browse_agent.llm import OpenAICompatibleChatClient


DEFAULT_AUTH_STATE_PATH = Path("auth/state.json")


def build_parser() -> argparse.ArgumentParser:
    """定义命令行参数，方便从终端启动一次标注页面自动化任务。"""
    parser = argparse.ArgumentParser(
        description="在数据标注网页上运行 ReAct 浏览器 agent。"
    )
    parser.add_argument("--url", required=True, help="要打开的标注页面 URL。")
    parser.add_argument("--task", required=True, help="自然语言描述的标注目标。")
    parser.add_argument("--max-steps", type=int, default=50, help="ReAct 最大迭代步数。")
    parser.add_argument("--browser", default="chromium", choices=["chromium", "firefox", "webkit"])
    parser.add_argument("--headed", action="store_true", help="显示浏览器窗口。")
    parser.add_argument("--slow-mo", type=int, default=0, help="Playwright 动作延迟，单位毫秒。")
    parser.add_argument("--viewport-width", type=int, default=1920)
    parser.add_argument("--viewport-height", type=int, default=1080)
    parser.add_argument("--storage-state", help="从 JSON 文件加载 Playwright 登录态/会话状态。")
    parser.add_argument("--save-storage-state", help="退出时把登录态/会话状态保存到 JSON 文件。")
    parser.add_argument("--no-auto-auth-state", action="store_true", help="关闭默认登录态自动保存/复用。")
    parser.add_argument("--no-wait-for-login", action="store_true", help="遇到登录/授权页时不等待人工登录。")
    parser.add_argument("--login-timeout", type=float, default=600, help="人工登录最长等待秒数。")
    parser.add_argument("--login-check-interval", type=float, default=2, help="登录状态检查间隔秒数。")
    parser.add_argument("--skip-llm-check", action="store_true", help="跳过启动前 LLM 连通性检查。")
    parser.add_argument("--close-browser-on-finish", action="store_true", help="运行结束后立即关闭浏览器。")
    parser.add_argument("--allow-submit", action="store_true", help="允许 agent 自动点击提交/继续下一题；默认禁止。")
    parser.add_argument("--no-workflow-memory", action="store_true", help="关闭同队列页面流程记忆。")
    parser.add_argument("--workflow-memory-dir", default="memory/workflows", help="队列级页面流程记忆保存目录。")
    parser.add_argument("--reset-workflow-memory", action="store_true", help="清空当前 URL 对应队列的页面流程记忆后重新学习。")
    parser.add_argument("--no-vision", action="store_true", help="调用 LLM 时不附带浏览器截图。")
    return parser


def resolve_auth_state_paths(args: argparse.Namespace) -> tuple[str | None, str | None]:
    """默认使用 auth/state.json：首次登录后保存，后续启动自动复用。"""
    storage_state = args.storage_state
    save_storage_state = args.save_storage_state
    if args.no_auto_auth_state:
        return storage_state, save_storage_state

    default_path = str(DEFAULT_AUTH_STATE_PATH)
    if storage_state is None and DEFAULT_AUTH_STATE_PATH.exists():
        storage_state = default_path
    if save_storage_state is None:
        save_storage_state = storage_state or default_path
    return storage_state, save_storage_state


def check_llm_connection(config: AgentConfig) -> None:
    """启动浏览器前先确认 LLM 配置可用，避免跑到一半才因鉴权失败退出。"""
    client = OpenAICompatibleChatClient(
        api_key=config.api_key,
        base_url=config.base_url,
        model_id=config.model_id,
        temperature=0,
        max_tokens=8,
    )
    if config.use_vision:
        client.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请只回复 OK"},
                        {"type": "image_url", "image_url": {"url": _tiny_png_data_url()}},
                    ],
                }
            ]
        )
    else:
        client.complete([{"role": "user", "content": "请只回复 OK"}])


def _tiny_png_data_url() -> str:
    """生成一张符合视觉模型尺寸要求的 16x16 PNG，用于启动前连通性检查。"""
    width = height = 16
    raw = b"".join(b"\x00" + b"\xff\xff\xff" * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def main() -> int:
    args = build_parser().parse_args()

    # LLM 相关配置统一从 .env / 环境变量读取，命令行只覆盖本次运行参数。
    config = AgentConfig.from_env(
        max_steps=args.max_steps,
        use_vision=not args.no_vision,
    )
    if not args.skip_llm_check:
        try:
            check_llm_connection(config)
        except Exception as exc:
            print(f"LLM 连通性检查失败: {type(exc).__name__}: {exc}")
            print("请检查 .env 中的 LLM_API_KEY、LLM_MODEL_ID、LLM_BASE_URL。")
            print("如果你刚刚修改过 .env，请重新运行命令；程序现在会优先使用 .env 覆盖旧环境变量。")
            return 2

    wait_for_login = not args.no_wait_for_login
    storage_state, save_storage_state = resolve_auth_state_paths(args)

    if storage_state:
        print(f"登录态加载: {storage_state}")
    if save_storage_state:
        print(f"登录态保存: {save_storage_state}")

    # Agent 内部会创建 Playwright 浏览器会话，并按 ReAct 循环执行动作。
    agent = ReActBrowserAgent(
        config=config,
        browser_name=args.browser,
        headed=args.headed or wait_for_login,
        slow_mo=args.slow_mo,
        viewport_width=args.viewport_width,
        viewport_height=args.viewport_height,
        storage_state=storage_state,
        save_storage_state=save_storage_state,
        wait_for_login=wait_for_login,
        login_timeout_seconds=args.login_timeout,
        login_check_interval_seconds=args.login_check_interval,
        keep_browser_open=not args.close_browser_on_finish,
        allow_submit=args.allow_submit,
        use_workflow_memory=not args.no_workflow_memory,
        workflow_memory_dir=args.workflow_memory_dir,
        reset_workflow_memory=args.reset_workflow_memory,
    )
    result = agent.run(url=args.url, task=args.task)

    # 输出最终结论和最后一张截图，便于人工复核这次标注过程。
    print(result.final_answer)
    print(f"执行步数: {len(result.steps)}")
    print(f"最后截图: {result.last_observation.screenshot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
