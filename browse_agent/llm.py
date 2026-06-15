from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LLMResponse:
    """保留模型文本输出，同时留下原始响应用于排查问题。"""

    text: str
    raw: dict[str, Any]


class OpenAICompatibleChatClient:
    """最小 OpenAI 兼容 Chat Completions 客户端。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model_id: str,
        temperature: float = 0.1,
        max_tokens: int = 1200,
        auth_retry_count: int = 3,
        env_path: str | Path = ".env",
    ) -> None:
        self.api_key = api_key
        self.chat_url = self._normalize_chat_url(base_url)
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.auth_retry_count = max(1, auth_retry_count)
        self.env_path = Path(env_path)

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        """发送一轮对话请求，并返回模型生成的消息文本。"""
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")

        last_http_error: tuple[int, str] | None = None
        for attempt in range(1, self.auth_retry_count + 1):
            request = urllib.request.Request(
                self.chat_url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )

            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_http_error = (exc.code, detail)
                if not self._should_retry_http_error(exc.code, detail, attempt):
                    raise RuntimeError(f"LLM 请求失败，HTTP {exc.code}: {detail}") from exc
                self._reload_api_key_from_env()
                time.sleep(min(2 ** (attempt - 1), 5))
            except urllib.error.URLError as exc:
                raise RuntimeError(f"LLM 请求失败: {exc.reason}") from exc
        else:
            code, detail = last_http_error or (0, "未知错误")
            raise RuntimeError(f"LLM 请求失败，HTTP {code}: {detail}")

        # 兼容 OpenAI Chat Completions 的标准返回结构：choices[0].message.content。
        try:
            text = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"LLM 响应结构不符合预期: {raw}") from exc

        if not isinstance(text, str):
            raise RuntimeError(f"LLM 消息内容不符合预期: {text!r}")
        return LLMResponse(text=text, raw=raw)

    def _should_retry_http_error(self, code: int, detail: str, attempt: int) -> bool:
        """DashScope 偶发 401 时先重载 .env 并短暂重试，避免中途直接丢流程。"""
        if attempt >= self.auth_retry_count:
            return False
        transient_codes = {429, 500, 502, 503, 504}
        if code in transient_codes:
            return True
        detail_lower = detail.lower()
        return code == 401 and (
            "invalid_api_key" in detail_lower
            or "incorrect api key" in detail_lower
            or "apikey-error" in detail_lower
        )

    def _reload_api_key_from_env(self) -> None:
        """允许用户在浏览器保持打开时修正 .env，下一次重试立即使用新 key。"""
        if not self.env_path.exists():
            return
        for raw_line in self.env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() != "LLM_API_KEY":
                continue
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ["LLM_API_KEY"] = value
                self.api_key = value
            return

    @staticmethod
    def _normalize_chat_url(base_url: str) -> str:
        """允许 .env 中填写域名、/v1 或完整 /chat/completions 地址。"""
        normalized = base_url.rstrip("/")
        if normalized.endswith("/chat/completions"):
            return normalized
        if normalized.endswith("/v1"):
            return f"{normalized}/chat/completions"
        return f"{normalized}/v1/chat/completions"
