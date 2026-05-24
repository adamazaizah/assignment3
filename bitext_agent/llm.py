"""Thin wrapper around the Nebius Token Factory chat completion API."""
from __future__ import annotations

from typing import Literal

from langchain_openai import ChatOpenAI

from .config import settings

Role = Literal["agent", "router"]


def build_llm(role: Role = "agent", temperature: float = 0.0) -> ChatOpenAI:
    """Return a ``ChatOpenAI`` instance pointed at Nebius Token Factory.

    Two roles are supported:

    * ``"agent"`` – the main reasoning + tool-calling model
      (default: Llama-3.3-70B-Instruct).
    * ``"router"`` – a smaller / cheaper model used by the router node and
      by helper utilities such as summarisation and profile updates
      (default: Llama-3.1-8B-Instruct).
    """
    model = settings.agent_model if role == "agent" else settings.router_model
    if not settings.nebius_api_key:
        raise RuntimeError(
            "NEBIUS_API_KEY is not set. Add it to your environment or .env file."
        )
    return ChatOpenAI(
        model=model,
        api_key=settings.nebius_api_key,
        base_url=settings.nebius_base_url,
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )
