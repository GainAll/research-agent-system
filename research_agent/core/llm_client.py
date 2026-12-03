"""
llm_client -- DeepSeek API 客户端封装

职责：集中管理 LLM 配置加载和调用，隔离外部 API 依赖。
设计意图：所有 LLM 调用都经过这个模块，未来换模型供应商时只改这里。
  API key 只从 .env 读取，不进代码——数据安全边界。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-pro"


@dataclass(frozen=True)
class LLMConfig:
    """LLM 调用所需配置；集中管理后，换模型供应商时边界更清楚。"""

    api_key: str
    base_url: str
    model: str


def load_llm_config() -> LLMConfig:
    """Load DeepSeek configuration from local environment variables."""
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError(
            "DEEPSEEK_API_KEY is not set. Put it in the local .env file."
        )

    return LLMConfig(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
        model=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
    )


def create_client(config: LLMConfig) -> OpenAI:
    """Create an OpenAI-compatible client for DeepSeek."""
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
    )


def generate_chat_completion(
    messages: list[dict[str, str]],
    temperature: float = 0.2,
) -> str:
    """Send messages to DeepSeek and return the generated text."""
    config = load_llm_config()
    client = create_client(config)

    response = client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=temperature,
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("LLM returned an empty response.")

    return content
