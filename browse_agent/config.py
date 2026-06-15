from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_env_file(path: str | Path = ".env", *, override: bool = True) -> None:
    """读取简单的 .env 文件，并默认覆盖当前进程里的同名变量。"""
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value


@dataclass(frozen=True)
class AgentConfig:
    """Agent 运行所需的 LLM 配置和 ReAct 循环参数。"""

    api_key: str
    model_id: str
    base_url: str
    max_steps: int = 50
    temperature: float = 0.1
    max_tokens: int = 1200
    use_vision: bool = True

    @classmethod
    def from_env(cls, env_path: str | Path = ".env", **overrides: object) -> "AgentConfig":
        """从环境变量构造配置，并允许调用方覆盖少量运行参数。"""
        load_env_file(env_path, override=True)

        api_key = str(overrides.get("api_key") or os.getenv("LLM_API_KEY") or "")
        model_id = str(overrides.get("model_id") or os.getenv("LLM_MODEL_ID") or "")
        base_url = str(overrides.get("base_url") or os.getenv("LLM_BASE_URL") or "")

        missing = [
            name
            for name, value in {
                "LLM_API_KEY": api_key,
                "LLM_MODEL_ID": model_id,
                "LLM_BASE_URL": base_url,
            }.items()
            if not value
        ]
        if missing:
            # 尽早暴露配置问题，避免启动浏览器后才发现模型不可用。
            joined = ", ".join(missing)
            raise RuntimeError(f"缺少 LLM 配置: {joined}")

        return cls(
            api_key=api_key,
            model_id=model_id,
            base_url=base_url,
            max_steps=int(overrides.get("max_steps") or 50),
            temperature=float(overrides.get("temperature") or 0.1),
            max_tokens=int(overrides.get("max_tokens") or 1200),
            use_vision=bool(overrides.get("use_vision", True)),
        )
